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
// This file provides the implementation of the StructEmitter class.
//
//===----------------------------------------------------------------------===//

#include "StructEmitter.h"
#include "ExprNodes.h"
#include "IREmitter.h"
#include "MojoUtils.h"
#include "OverloadSet.h"
#include "ParserBase.h"
#include "ParserEvaluationContext.h"
#include "Traits.h"

#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/KGENUtils.h"
#include "Mojo/LITDialect/LITUtils.h"
#include "Mojo/LITDialect/OriginTrackable.h"
#include "Mojo/MojoParser/ASTDecl.h"
#include "Mojo/MojoParser/DeclResolver.h"
#include "Support/Compiler/OperationUtils.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "llvm/ADT/StringExtras.h"

using namespace M;
using namespace M::KGEN;
using namespace M::KGEN::LIT;

/// Check if a parameterized field type conditionally conforms to a builtin
/// trait under the `assumptions` set of the function's where-clause
/// constraints. Constructs a conforms_to proposition and delegates to
/// isImplicationProven.
///
/// Returns the resolved TraitDeclOp on success (for reuse in code-gen),
/// or a null TraitDeclOp if no conditional conformance was found.
static TraitDeclOp fieldConditionallyConformsToBuiltin(ASTType fieldType,
                                                       StringRef traitName,
                                                       SharedState &shared,
                                                       ASTDecl &structDecl,
                                                       TypedAttr assumptions) {
  auto paramType = dyn_cast<ParamType>(fieldType);
  if (!paramType)
    return {};

  TraitASTDecl *traitDecl =
      shared.lookupBuiltinTrait(traitName, structDecl.getLoc());
  if (!traitDecl)
    return {};

  TraitDeclOp traitOp = traitDecl->getOp();

  TypedAttr fieldParam = getCanonicalAttr(paramType.getParam());
  SmallVector<TraitSymbolAttr> traitSymbols = {
      TraitSymbolAttr::get(traitDecl->getSymbolRef())};
  auto traitType = TraitType::get(fieldParam.getContext(), traitSymbols);
  auto conformsTo =
      TypeConformsToTraitAttr::get(fieldParam, traitType.getPValue());

  if (isImplicationProven(conformsTo, assumptions))
    return traitOp;
  return {};
}

//===----------------------------------------------------------------------===//
// FunctionEmitter
//===----------------------------------------------------------------------===//

static FnOp createFunction(
    ASTDecl &parent, StringRef name, ArrayRef<ParamDeclAttr> params,
    PogListAttr paramListAttrs, ArrayRef<Type> argTypes,
    ArrayRef<ArgConvention> argConventions, PogListAttr argListAttrs,
    Type resultType, SpecialFunctionKind specialFnID, SMLoc loc,
    ImplicitLocOpBuilder &builder, FnEffects fnEffects, StringRef suffix,
    bool synthetic, InlineLevel inlineLevel,
    NestedOriginAccess nestedOriginAccess = NestedOriginAccess::Unrestricted,
    FnOp prototype = {}) {
  MLIRContext *ctx = parent.getContext();
  SharedState &shared = parent.getShared();

  // Replace all `ImplicitOriginRefAttr` with `ParamRefDeclAttr`s that point to
  // explicitly *named* parameter-decls.
  ImplicitOriginToNameRefAttrReplacer indexReplacer(ctx);

  // The caller specifies all the input types, which means that all the input
  // reference types that carry implicit origins will already have them
  // specified with names, so dig those out and use them as parameters.
  // If the caller provided indexed inputs, rewrite them to named inputs as our
  // body will expect.
  SmallVector<Type> adjustedArgTypes;
  for (auto [argNo, argTypeMaybeWithIndices, argConv] :
       llvm::enumerate(argTypes, argConventions)) {
    auto argTypeNoIndices = indexReplacer.replace(argTypeMaybeWithIndices);
    adjustedArgTypes.push_back(argTypeNoIndices);
    if (!hasImplicitOrigin(argConv))
      continue;

    // Dig out the origin decl.
    auto refArgType = cast<RefType>(argTypeNoIndices);
    auto originAttr = refArgType.getOrigin();
    ParamDeclAttr decl;
    // If this is a reference to a named one already, just reuse the name.
    if (auto originRef =
            dyn_cast<ParamDeclRefAttr>(OriginMutCastAttr::strip(originAttr))) {
      assert(isa<OriginType>(originRef.getType()) &&
             "origins should have OriginType");
      // Look through a cast to get the name, but use the expected mutability of
      // the origin type.
      decl = ParamDeclAttr::get(originRef.getName(), originAttr.getType());
    }
    // Only add a param decl if it doesn't already exist (and we don't already
    // plan to add it).
    bool foundExisting = false;
    for (auto &existingParam : params) {
      if (existingParam.getName() == decl.getName() &&
          existingParam.getType() == decl.getType()) {
        foundExisting = true;
      }
    }
    for (auto &existingParam : indexReplacer.getNewOriginParamDecls()) {
      if (existingParam.getName() == decl.getName() &&
          existingParam.getType() == decl.getType()) {
        foundExisting = true;
      }
    }
    if (!foundExisting)
      indexReplacer.getNewOriginParamDecls().push_back(decl);
  }
  Type adjustedResultType = indexReplacer.replace(resultType);
  size_t numImplicitOriginDecls = indexReplacer.getNewOriginParamDecls().size();

  auto metadata = FnOriginMetadataAttr::get(
      argListAttrs.getContext(), numImplicitOriginDecls,
      getOriginsAccessibleByParams(paramListAttrs, params, shared,
                                   /*captureOrigins=*/nullptr),
      typeMentionsInteriorOrigins(adjustedResultType,
                                  shared.cachedOriginFinder),
      nestedOriginAccess);
  FunctionType functionType =
      builder.getFunctionType(adjustedArgTypes, {adjustedResultType});
  Location location = shared.translateLocation(loc);
  FnTypeGeneratorType sigGen = FuncTypeGeneratorType::remapToFuncTypeGenerator(
      params, functionType, argConventions, fnEffects, metadata, paramListAttrs,
      [&] { return mlir::emitError(location); }, argListAttrs);
  // Strip off the named origin decl references and replace them with indices.
  // We keep the named parameters in the ParamDeclAttr list on the FnOp and
  // in the BBArgs.
  sigGen = sigGen.replaceImplicitOriginsWithIndexes(
      indexReplacer.getNewOriginParamDecls());

  StringAttr sourceName = builder.getStringAttr(name);
  StringAttr mangledName = builder.getStringAttr(
      DeclResolver::getMangledName(sourceName, parent, sigGen).getValue() +
      suffix);

  // If a function with this signature already exists in the struct, don't
  // create a new one. Return null to indicate that there was an existing
  // method.
  if (shared.lookupSymbolIn(&parent, mangledName))
    return nullptr;

  // A fieldwise initializer already has an unresolved FnOp so it can
  // participate in source lookup before its signature is known. Fill in
  // that same op and replace `sym_namex` with the mangled `sym_name`.
  // Other synthesized methods have no stub and get a new op here.
  FnOp fnOp = prototype;
  if (fnOp) {
    fnOp.setSymNameAttr(mangledName);
    fnOp.setFuncTypeGenerator(sigGen);
    fnOp->removeAttr("sym_namex");
  } else {
    fnOp = FnOp::create(builder, mangledName, sourceName, sigGen);
  }

  // Set the attributes on the FnOp in bulk.
  NamedAttrList attrs = fnOp->getAttrDictionary();

  if (SpecialFunctionInfo::get(specialFnID).isImplicitlyStatic())
    attrs.set(fnOp.getIsStaticAttrName(), UnitAttr::get(ctx)); // True.

  // Figure out the full set of parameter declarations, this is the explicit
  // parameter declarations + implicit origins.
  SmallVector<ParamDeclAttr> fullParams;
  llvm::append_range(fullParams, params);
  llvm::append_range(fullParams, indexReplacer.getNewOriginParamDecls());
  if (!fullParams.empty()) {
    attrs.set(fnOp.getParamsAttrName(),
              builder.getAttr<ParamDeclArrayAttr>(fullParams));
  }

  attrs.set(fnOp.getSpecialFnKindAttrName(),
            builder.getI8IntegerAttr(uint8_t(specialFnID)));
  attrs.set(fnOp.getSyntheticAttrName(), UnitAttr::get(ctx)); // True.
  attrs.set(fnOp.getFunctionTypeAttrName(), TypeAttr::get(functionType));
  attrs.set(fnOp.getInlineLevelAttrName(),
            getInlineLevelAttr(ctx, inlineLevel));
  fnOp->setAttrs(attrs.getDictionary(ctx));

  // Generate a debug subprogram for this function.
  shared.setLocationDebugScope(fnOp);
  if (!fnOp.getBody())
    fnOp.getBodyRegion().push_back(new Block());
  for (Type argType : adjustedArgTypes)
    fnOp.getBody()->addArgument(argType, fnOp.getLoc());
  return fnOp;
}

std::pair<FnOp, DefASTDecl *> FunctionEmitter::synthesizeFunction(
    ASTDecl &parent, StringRef name, ArrayRef<ParamDeclAttr> params,
    PogListAttr paramListAttrs, ArrayRef<Type> argTypes,
    ArrayRef<ArgConvention> argConventions, PogListAttr argListAttrs,
    Type resultType, SpecialFunctionKind specialFnID, SMLoc loc,
    ImplicitLocOpBuilder &builder, FnEffects fnEffects, StringRef suffix,
    bool synthetic, InlineLevel inlineLevel,
    NestedOriginAccess nestedOriginAccess) {
  FnOp funcOp = createFunction(parent, name, params, paramListAttrs, argTypes,
                               argConventions, argListAttrs, resultType,
                               specialFnID, loc, builder, fnEffects, suffix,
                               synthetic, inlineLevel, nestedOriginAccess);

  // Return null if the function already exists with the same signature.
  if (!funcOp)
    return {nullptr, nullptr};

  // Register the method in the struct.
  auto &funcDecl = cast<DefASTDecl>(shared.declResolver->addFullyResolvedDecl(
      funcOp.getOperation(), StringAttr::get(shared.getContext(), name), loc,
      &parent));
  funcDecl.createIRSignatureDecls(*shared.declResolver);

  // Synthesized functions skip DeclResolution's insertKnownAssumptions, so
  // inject the fn's where-clause constraints as known assumptions here,
  // when the ASTDecl is first created.
  funcDecl.insertKnownAssumptions(paramListAttrs.getBodyConstraints());

  // Set the symbol and notice if we are redeclaring something.
  [[maybe_unused]] Operation *existing =
      shared.declResolver->finalizeFuncSignature(funcOp, funcDecl);
  assert(!existing && "unexpected redefinition of synthesized method");

  return {funcOp, &funcDecl};
}

FnOp StructEmitter::synthesizeDefaultTraitMethodWrapper(
    DefASTDecl &existingDecl, StringRef name,
    FnTypeGeneratorType wrapperSignature, FnOp traitFn, ASTDecl *traitFnDecl,
    ImplicitLocOpBuilder &builder, StringRef suffix,
    ConstraintAttr conformanceConstraint) {

  assert(existingDecl.resolvedness <= DeclResolvedness::signature &&
         "synthesizeMethodInStruct is only valid on non-body resolved Fn "
         "ASTDecls");

  // Extract signature components from the high-level types
  FuncType fnType = wrapperSignature.getBody();
  ArrayRef<Type> inputTypes = fnType.getArguments();

  PogListAttr traitArgListAttrs =
      traitFn.getFuncTypeGenerator().getArgListAttrs();

  ArrayRef<ParamDeclAttr> params = traitFn.getParams().drop_back(
      wrapperSignature.getNumImplicitOriginDecls());

  SmallVector<ParamDeclAttr> mangledParams;
  for (auto [param, paramTy] :
       llvm::zip_equal(params, wrapperSignature.getInputParamTypes())) {
    // Mangle the param name if a conflict exists -- this is needed for cases
    // where the struct we're creating the wrapper function in has a param with
    // the same name as one defined by the default trait method, for example:
    //
    // trait Foo:
    //   def foo[x: Int](): ...
    //
    // struct Bar[x: Int](Foo): ...
    //
    // We use the type from the wrapped signature (whose `_Self` has been
    // substituted) but reusing the name from the original trait function.
    StringAttr mangledName =
        structDecl.mangleUserDefinedParamName(param.getName());
    // Remap to name based rep.
    ParamDeclAttr newParamDecl = ParamDeclAttr::get(
        mangledName, replaceIndexRefsWithNamedRefs(paramTy, mangledParams));
    mangledParams.push_back(newParamDecl);
  }

  // 'wrapperSignature' is generated by 'getTraitFunctionSignature' in
  // Traits.cpp and remaps param decl ref attrs to index ref attrs (for the sake
  // of comparing struct methods to trait methods to check conformances).
  //
  // Since we're also using it in this function to help synthesize a
  // default trait method wrapper function we must map ParamIndexRefAttrs back
  // to ParamDeclRefAttrs. (Otherwise we'd have a mismatch in expected types in
  // the lit.call op we later materialize in populateDefaultedTraitFunction).
  //
  // See DCRTODS in arcana/Generics.md for more details.
  SmallVector<Type> argTypes;
  SmallVector<ArgConvention> argConventions;
  for (auto [idx, argType] : llvm::enumerate(inputTypes)) {
    argTypes.push_back(replaceIndexRefsWithNamedRefs(argType, mangledParams));
    argConventions.push_back(fnType.getArgConvention(idx));
  }

  // Make sure we remap any IndexRefAttrs in the result type as well
  Type resultType = replaceIndexRefsWithNamedRefs(
      wrapperSignature.getResultType(), mangledParams);

  InlineLevel inlineLevel = InlineLevel::Automatic;
  if (structDeclOp.getConvention() == TypeConvention::RegisterPassableTrivial)
    inlineLevel = InlineLevel::AlwaysNoDebug;

  SmallVector<ConstraintAttr> bodyConstraints;
  if (conformanceConstraint &&
      !isTriviallyTrueConstraint(conformanceConstraint))
    bodyConstraints.push_back(conformanceConstraint);

  PogListAttr wrapperParamListAttrs = wrapperSignature.getParamListAttrs();
  PogListAttr paramListAttrs = PogListAttr::get(
      wrapperParamListAttrs.getContext(), wrapperParamListAttrs.getPogs(),
      bodyConstraints, wrapperParamListAttrs.getOrigVariadicConvention());
  FnOp funcOp =
      createFunction(structDecl, name, mangledParams, paramListAttrs, argTypes,
                     argConventions, traitArgListAttrs, resultType,
                     SpecialFunctionKind::kNormal, structDecl.getLoc(), builder,
                     traitFn.getFuncTypeGenerator().getFnEffects(), suffix,
                     /*synthetic=*/true, inlineLevel);

  if (!funcOp)
    return nullptr;

  // createFunction first calls FuncTypeGeneratorType::remapToFuncTypeGenerator
  // on the passed in arg/result types and constructs the FnOp with that. Part
  // of what that function does is remap ParamDeclRefAttrs to IndexRefAttrs of
  // arg/result types. Set the proper FunctionType here.
  //
  // TODO: Should this logic just go right into createFunction?
  funcOp.setFunctionType(FunctionType::get(
      funcOp.getContext(), funcOp.getFunctionType().getInputs(), {resultType}));

  // Attach the new operation to the provided declaration.
  existingDecl.setOp(funcOp);
  existingDecl.resolvedness = DeclResolvedness::signature;
  if (existingDecl.getParamDecls().empty() &&
      existingDecl.getArgDecls().empty())
    existingDecl.createIRSignatureDecls(*shared.declResolver);

  [[maybe_unused]] Operation *existing =
      shared.declResolver->finalizeFuncSignature(funcOp, existingDecl);
  assert(!existing &&
         "unexpected redefinition when synthesizing method into existing decl");

  existingDecl.insertKnownAssumptions(paramListAttrs.getBodyConstraints());

  assert(funcOp && "Couldn't synthesize default trait wrapper in body");

  funcOp.setInheritedFromAttr(
      TraitSymbolAttr::get(traitFnDecl->getParentDecl()->getSymbolRef()));
  // Annotate with metadata linking back to trait default implementation. The
  // trait names the conformance this wrapper satisfies; the function symbol is
  // what `populateDefaultedTraitFunction` forwards the call to.
  funcOp.setDefaultFnRefAttr(traitFnDecl->getSymbolRef());

  // Right now there's not really a great way to re-apply the decorators that
  // were on the defaulted trait method to the struct's wrapper lit.fn op, but
  // fortunately all the behavior for our current set of decorators is limited
  // changing the def op's signature or attribute values.
  if (traitFn.getIsStatic())
    funcOp.setIsStatic(true);

  if (traitFn.isImplicitConversion())
    funcOp.setImplicitConversion(traitFn.getImplicitConversion());

  if (traitFn.isExternal())
    funcOp.setExternal(true);

  funcOp.setExportKind(traitFn.getExportKind());

  if (!traitFn.getFnAttrs().empty())
    funcOp.setFnAttrsAttr(traitFn.getFnAttrsAttr());

  if (!traitFn.getFnArgAttrs().empty())
    funcOp.setFnArgAttrsAttr(traitFn.getFnArgAttrsAttr());

  funcOp.setInlineLevelAttr(getInlineLevelAttr(
      funcOp.getContext(), KGEN::InlineLevel::AlwaysNoDebug));

  // When we're in the LSP we may not fully body resolve the wrapper
  // functions. Add a EndFnOp with unresolved=True so we can still verify
  // cleanly in passes run by the check LIT pipeline.
  auto atBlockEndBuilder = OpBuilder::atBlockEnd(funcOp.getBody());
  EndFnOp::create(atBlockEndBuilder, funcOp.getLoc(), /*unresolved=*/true);

  return funcOp;
}

/// Populates a struct's default trait method wrapper with the IR to actually
/// call the the trait method its wrapping. Takes the stub function that was
/// created during synthesizeDefaultTraitMethodWrapper and forwards all the
/// arguments of the FnOp created there to the call op on the actual defaulted
/// trait method.
LogicalResult
StructEmitter::populateDefaultedTraitFunction(DefASTDecl &fnDecl) {
  auto fn = fnDecl.getOp();
  auto &structDecl = cast<StructASTDecl>(*fnDecl.getParentDecl());
  ASTType structSelfType = structDecl.getSelfType();

  RaiseContext raiseContext(fn);
  IREmitter emitter(fnDecl, EC_Trait, nullptr, &raiseContext);
  fn.getBody()->clear(); // Remove the lit.end_fn

  emitter.builder = OpBuilder::atBlockBegin(fn.getBody());

  auto defaultFnRefAttr = fn.getDefaultFnRef();
  assert(defaultFnRefAttr &&
         "defaultFnRef attribute should always be present on a"
         " default-method stub");

  // Look up the trait's default implementation function
  DefASTDecl *traitDefaultMethodDecl =
      shared.declResolver->getDeclForFuncSymbol(*defaultFnRefAttr);
  assert(traitDefaultMethodDecl &&
         "Could not find trait default method implementation");

  ASTDecl *parentTraitDecl = traitDefaultMethodDecl->getParentDecl();
  [[maybe_unused]] LogicalResult result =
      fnDecl.getShared().getDeclResolver().resolveSignature(*parentTraitDecl,
                                                            fnDecl.getLoc());
  assert(result.succeeded() && "failed to resolve signature");

  TraitType parentTrait =
      cast<TraitASTDecl>(parentTraitDecl)->getOp().getCanonicalTrait();
  SyntheticNode synthNode(structDecl.getLoc());
  CValue selfTypeCValue(structSelfType.mlirType);
  PValue selfAsTrait = emitter.emitMetaTypeToTraitConversion(
      {selfTypeCValue, &synthNode}, parentTrait);

  // emitMetaTypeToTraitConversion can fail if the struct holding the defaulted
  // trait function wrapper didn't conform to the trait due to an unimplemented
  // function.
  // Simply bail early without worrying about the body of the lit.fn op we're
  // currently working on as compilation will fail anyways.
  if (selfAsTrait.isNull()) {
    fnDecl.setErroneous();
    return failure();
  }

  FnOp traitDefaultMethodOp = traitDefaultMethodDecl->getOp();
  auto fnTypeGen = traitDefaultMethodOp.getFullSignature();

  auto &builder = *emitter.builder;

  // Collect the bindings needed to call the trait method in this.
  SmallVector<TypedAttr> callParamBindings;

  callParamBindings.push_back(selfAsTrait.get());

  auto fnParams =
      fn.getParams().drop_back(fnTypeGen.getNumImplicitOriginDecls());

  for (ParamDeclAttr param : fnParams)
    callParamBindings.push_back(KGEN::ParamDeclRefAttr::get(param));

  // create a specialized generator from the fnTypeGen
  FuncTypeGeneratorType specializedGenerator =
      fnTypeGen.getSpecializedGenerator(
          ParamsBindingArrayAttr::get(fn.getContext(), callParamBindings),
          &fnDecl.getShared().getEvaluationContext(), fn.getLoc());

  // Bail if specialization failed (already diagnosed)
  if (!specializedGenerator) {
    fnDecl.setErroneous();
    return failure();
  }

  TypedAttr typedSymbol = traitDefaultMethodOp.getBoundSymbolRef(
      fnDecl.getShared().getEvaluationContext(), callParamBindings);

  SmallVector<Value> operands(fn.getArguments().begin(),
                              fn.getArguments().end());

  // Determine the values for all of the implicit origins that need to be passed
  // to the calls.  These are the origins of any reference argument.
  SmallVector<TypedAttr> implicitOrigins;
  auto argConvs = fnTypeGen.getArgConventions();
  for (auto [idx, val, conv] : llvm::enumerate(operands, argConvs)) {
    if (hasImplicitOrigin(conv))
      implicitOrigins.push_back(cast<LIT::RefType>(val.getType()).getOrigin());
  }

  FuncType specializedFnType = cast<FuncType>(specializedGenerator.getBody());
  ArrayRef<Type> resultTypes = specializedFnType.getResults();
  auto callOp = LIT::CallOp::create(builder, fn.getLoc(), resultTypes,
                                    typedSymbol, implicitOrigins, operands);
  emitter.emitCallControlFlow(*callOp, specializedFnType, nullptr);

  emitter.emitNormalReturn(fn.getLoc(), callOp->getResult(0));

  fnDecl.resolvedness = DeclResolvedness::body;
  return success();
}

//===----------------------------------------------------------------------===//
// StructEmitter
//===----------------------------------------------------------------------===//

StructEmitter::StructEmitter(StructASTDecl &structDecl)
    : FunctionEmitter(structDecl.getShared()), structDecl(structDecl) {
  structDeclOp = structDecl.getOp();
}

std::pair<FnOp, DefASTDecl *> StructEmitter::synthesizeMethodInStruct(
    StringRef name, ArrayRef<Type> argTypes,
    ArrayRef<ArgConvention> argConventions, PogListAttr argListAttrs,
    Type resultType, SpecialFunctionKind specialFnID, FnEffects fnEffects,
    StringRef suffix, bool synthetic) {
  return synthesizeMethodInStruct(
      name, /*params=*/{}, /*paramListAttrs=*/PogListAttr::get(getContext()),
      argTypes, argConventions, argListAttrs, resultType, specialFnID,
      fnEffects, suffix, synthetic);
}

std::pair<FnOp, DefASTDecl *> StructEmitter::synthesizeMethodInStruct(
    StringRef name, ArrayRef<ParamDeclAttr> params, PogListAttr paramListAttrs,
    ArrayRef<Type> argTypes, ArrayRef<ArgConvention> argConventions,
    PogListAttr argListAttrs, Type resultType, SpecialFunctionKind specialFnID,
    FnEffects fnEffects, StringRef suffix, bool synthetic) {
  ImplicitLocOpBuilder builder = ImplicitLocOpBuilder::atBlockEnd(
      structDeclOp.getLoc(), &structDeclOp.getFields().front());
  InlineLevel inlineLevel = InlineLevel::Automatic;
  // If the struct is TrivialRegisterPassable, make this
  // @always_inline("nodebug").
  if (structDeclOp.isRegisterPassableTrivial())
    inlineLevel = InlineLevel::AlwaysNoDebug;
  // A register-passable move transfers the representation even if copying it
  // would invoke user code. The transfer only accesses the two storage slots.
  bool skipsNestedOrigins = false;
  if (specialFnID == SpecialFunctionKind::kMoveCtor)
    skipsNestedOrigins = structDeclOp.isRegisterPassable();
  else if (specialFnID == SpecialFunctionKind::kCopyCtor ||
           specialFnID == SpecialFunctionKind::kDeinit)
    skipsNestedOrigins = structDeclOp.isRegisterPassableTrivial();
  return synthesizeFunction(
      structDecl, name, params, paramListAttrs, argTypes, argConventions,
      argListAttrs, resultType, specialFnID, structDecl.getLoc(), builder,
      fnEffects, suffix, synthetic, inlineLevel,
      skipsNestedOrigins ? NestedOriginAccess::ReadNone
                         : NestedOriginAccess::Unrestricted);
}

// Make the generated `__init__` visible to source lookup without resolving
// its signature. The stub records how it participates in overload lookup
// until field defaults can be evaluated using the struct's conformances.
void StructEmitter::declareFieldwiseInitializer(SMLoc loc, bool isImplicit) {
  auto &resolver = getDeclResolver();
  auto builder = OpBuilder::atBlockEnd(&structDeclOp.getFields().front());
  auto name = builder.getStringAttr("__init__");
  auto fn =
      resolver.createUnresolvedFunction(builder, structDecl.getLoc(), name);
  fn.setSynthetic(true);
  fn.setSpecialFnKind(uint8_t(SpecialFunctionKind::kInit));
  if (isImplicit)
    fn.setImplicitConversion(ImplicitConversionKind::Implicit);
  auto &decl = cast<DefASTDecl>(
      resolver.addDecl(fn, loc, name, &structDecl, {}, {}, /*indentation=*/-1));
  decl.markOrdinaryInitializer();
  if (!isImplicit)
    decl.markExplicitInitializer();
}

// Finalize the existing stub in place. Resolve pending defaults for the
// argument list, choose whether `Self` is returned directly or through an
// `out self` slot, and register the mangled symbol. The body is populated
// separately. Both the arguments and field stores follow declaration order.
LogicalResult StructEmitter::synthesizeFieldwiseInitSignature(
    DefASTDecl &decl, ArrayRef<StructFieldASTDecl *> fields,
    size_t keywordOnlyStart) {
  ASTType selfType = structDecl.getSelfType();
  auto &resolver = getDeclResolver();

  SmallVector<Type> argTypes;
  SmallVector<ArgConvention> argConventions;
  SmallVector<PogMetadataAttr> args;

  // Pass each field owned so copies happen at the call site and can be
  // avoided by passing a temporary or transferring an existing value.
  for (auto [idx, fieldDecl] : llvm::enumerate(fields)) {
    StructFieldOp fieldOp = fieldDecl->getOp();

    // If the field has a default value, make sure to resolve it so we can know
    // what it is.
    if (fieldDecl->hasDefaultValue() && !fieldOp.getInitValueAttr() &&
        failed(resolver.resolveBody(*fieldDecl, fieldDecl->getLoc())))
      return failure();

    ASTType fieldType = fieldOp.getType();
    StringRef name = fieldOp.getName();
    // A field named 'self' must not share the result slot's origin.
    StringRef originName = name == "self" ? "self.field" : name;
    argTypes.push_back(fieldType.getRefForArgument(originName, /*isMut=*/true));
    argConventions.push_back(ArgConvention::OwnedMem);

    auto kind =
        idx < keywordOnlyStart ? PassingKind::PosOrKw : PassingKind::KwOnly;
    TypedAttr init = fieldOp.getInitValueAttr();
    args.push_back(PogMetadataAttr::get(fieldOp.getNameAttr(), kind,
                                        VariadicKind::None, init));
  }

  // Add the 'out self' argument if memory-only.
  ASTType litResultType = selfType;
  bool hasRegisterResult =
      selfType.isRegisterPassable(structDecl.getLoc(), shared);
  if (!hasRegisterResult) {
    litResultType = shared.getNoneType();
    argTypes.push_back(selfType.getRefForArgument("self", /*isMut=*/true));
    argConventions.push_back(ArgConvention::ByRefResult);
    args.push_back(PogMetadataAttr::get(StringAttr::get(getContext(), "self"),
                                        PassingKind::Implicit));
  }

  auto builder = ImplicitLocOpBuilder::atBlockEnd(
      structDeclOp.getLoc(), &structDeclOp.getFields().front());
  FnOp funcOp = createFunction(
      structDecl, "__init__", {}, PogListAttr::get(getContext()), argTypes,
      argConventions, PogListAttr::get(getContext(), args), litResultType,
      SpecialFunctionKind::kInit, structDecl.getLoc(), builder, FnEffects(),
      /*suffix=*/"", /*synthetic=*/true, InlineLevel::AlwaysNoDebug,
      NestedOriginAccess::Unrestricted, decl.getOp());
  if (!funcOp)
    return emitError(decl.getLoc(), "conflicting fieldwise initializer");
  decl.createIRSignatureDecls(resolver);
  resolver.finalizeFuncSignature(funcOp, decl);
  return success();
}

LogicalResult StructEmitter::populateFieldwiseInit(DefASTDecl &decl) {
  FnOp funcOp = decl.getOp();
  ASTType selfType = structDecl.getSelfType();
  bool hasRegisterResult = !funcOp.getFuncTypeGenerator().hasMemoryOnlyResult();
  Block *body = funcOp.getBody();
  body->getTerminator()->erase();
  ImplicitLocOpBuilder builder =
      ImplicitLocOpBuilder::atBlockEnd(funcOp.getLoc(), body);
  IREmitter emitter(decl, builder);

  DebugInfo::DIBuilder::ScopeGuard diScopeGuard;
  if (shared.diBuilder)
    diScopeGuard = shared.diBuilder->pushScopeGuard(funcOp.getLocScope());

  Value selfValue;
  if (!hasRegisterResult) {
    selfValue = body->getArgument(body->getNumArguments() - 1);
  } else {
    // Register result needs a temporary.
    selfValue = emitter.emitVarDecl("self", selfType, funcOp.getLoc(),
                                    VarDeclKind::InitOutArg);
  }

  auto fields = structDecl.getFieldDecls();
  for (auto [arg, fieldDecl] : llvm::enumerate(fields)) {
    StructFieldOp fieldOp = fieldDecl->getOp();
    ASTType fieldType = fieldOp.getType();

    SMLoc fieldLoc = fieldDecl->getLoc();
    if (!fieldType.isImplicitlyCopyable(fieldLoc, shared, decl) &&
        !fieldType.isMovable(fieldLoc, shared, decl)) {
      auto diag = emitError(fieldLoc)
                  << "cannot synthesize fieldwise init because field '"
                  << fieldOp.getName()
                  << "' has non-copyable and non-movable type " << fieldType;
      return failure();
    }

    // Project self to the right field and store the RValue.
    auto fieldRef = RefStructGEROp::create(builder, selfValue, fieldOp,
                                           &shared.getEvaluationContext());
    SyntheticNode node(structDecl.getLoc());
    emitter.emitStoreToLValue({MRValue(body->getArgument(arg)), &node},
                              MLValue(fieldRef), EC_AttributeRefBase);
  }

  // For a register-passable result, load the result from the temporary.
  Value returnVal;
  if (hasRegisterResult) {
    SyntheticNode exprTmp(decl.getLoc());
    returnVal =
        emitter.emitSRValue({MRValue(selfValue), &exprTmp}, EC_ReturnValue);
  }

  // Finish off the function with a return + lit.endfunc.
  emitter.emitNormalReturn(funcOp.getLoc(), returnVal);
  return success();
}

static SmallVector<ConstraintAttr>
getDtorConstraints(ConstraintAttr conformanceConstraint) {
  SmallVector<ConstraintAttr> constraints;
  if (conformanceConstraint &&
      !isTriviallyTrueConstraint(conformanceConstraint))
    constraints.push_back(conformanceConstraint);
  return constraints;
}

FnOp StructEmitter::synthesizeEmptyDtor(ConstraintAttr conformanceConstraint) {
  DefASTDecl *dtorDecl = synthesizeEmptyDtorStub(conformanceConstraint);
  if (!dtorDecl)
    return {};
  diagnoseNonDeinitableFields(*dtorDecl, conformanceConstraint);
  return dtorDecl->getOp();
}

DefASTDecl *
StructEmitter::synthesizeEmptyDtorStub(ConstraintAttr conformanceConstraint) {
  auto builder = ImplicitLocOpBuilder::atBlockEnd(
      structDeclOp.getLoc(), &structDeclOp.getFields().front());

  // Figure out the type of the 'self' argument, which is always indirect since
  // it is owned.
  ASTType selfType = structDecl.getSelfType();
  if (!selfType)
    return {};

  selfType = selfType.getRefForArgument("self", /*isMut*/ true);
  StringAttr selfName = builder.getStringAttr("self");

  SmallVector<ConstraintAttr> constraints =
      getDtorConstraints(conformanceConstraint);

  // Create the FnOp and ASTDecl for the method.
  auto [funcOp, funcDecl] = synthesizeMethodInStruct(
      "__deinit__", /*params=*/{},
      /*paramListAttrs=*/
      PogListAttr::get(getContext(), /*numPogs=*/0, constraints),
      /*argTypes=*/{selfType.mlirType},
      /*argConvs=*/{ArgConvention::DeinitMem},
      /*argListAttrs=*/
      PogListAttr::get(getContext(), selfName, PassingKind::PosOnly),
      shared.getNoneType(), SpecialFunctionKind::kDeinit);
  if (!funcOp)
    return {};
  funcOp.setInlineLevelAttr(
      getInlineLevelAttr(funcOp.getContext(), InlineLevel::AlwaysNoDebug));

  DebugInfo::DIBuilder::ScopeGuard diScopeGuard;
  if (shared.diBuilder)
    diScopeGuard = shared.diBuilder->pushScopeGuard(funcOp.getLocScope());

  // Finish off the function with a return + lit.endfunc.
  builder = ImplicitLocOpBuilder::atBlockEnd(funcOp.getLoc(), funcOp.getBody());
  IREmitter::emitNormalReturn(builder);
  return funcDecl;
}

void StructEmitter::diagnoseNonDeinitableFields(
    DefASTDecl &dtorDecl, ConstraintAttr conformanceConstraint) {
  // Perform semantic analysis to make sure all the fields are implicitly
  // deletable. We would rather error in the parser than in check lifetimes.
  // We do this after creating the function so we don't emit a redundant error
  // complaining that a missing __deinit__ means the struct doesn't conform to
  // Deinitable.
  TypedAttr assumptions = conjoinAssumptions(
      structDecl.getScopeAssumptions(),
      buildAssumptions(getDtorConstraints(conformanceConstraint),
                       structDecl.getContext()));
  for (StructFieldOp fieldOp : structDeclOp.getFieldDecls()) {
    ASTType fieldType = fieldOp.getType();
    // Raw MLIR fields have no destructor to call.
    if (sugarIsa<NonStructTypeType>(fieldType.extractMetaType()))
      continue;

    TriBool confResult =
        fieldType
            .conformsToBuiltinTrait("Deinitable", structDecl.getLoc(), shared,
                                    assumptions)
            .first;
    if (confResult.isTrue())
      continue; // Yes, obviously conforms.
    if (fieldConditionallyConformsToBuiltin(fieldType, "Deinitable", shared,
                                            structDecl, assumptions))
      continue;

    emitError(fieldOp.getLoc()) << "field '" << fieldOp.getName()
                                << "' has non-'Deinitable' type " << fieldType;
    dtorDecl.setErroneous();
    break;
  }
}

FnOp StructEmitter::synthesizeEmptyMoveOrCopyInit(
    bool isMove, ConstraintAttr conformanceConstraint) {
  ASTType selfType = structDecl.getSelfType();
  MLIRContext *ctx = shared.getContext();
  Builder b(ctx);
  StringAttr srcName = b.getStringAttr(isMove ? "move" : "copy");

  // If the type is register passable trivial, the 'src' value will be
  // passed as a register, otherwise a reference.
  Type srcArgType = selfType.getRefForArgument(srcName.strref(), isMove);
  ArgConvention srcConv =
      isMove ? ArgConvention::DeinitMem : ArgConvention::ImmMem;

  SmallVector<ConstraintAttr> constraints;
  if (conformanceConstraint &&
      !isTriviallyTrueConstraint(conformanceConstraint))
    constraints.push_back(conformanceConstraint);

  Type selfArgType = selfType.getRefForArgument("self", /*isMut=*/true);
  auto argListAttrs =
      PogListAttr::get(ctx, {srcName, b.getStringAttr("self")},
                       {PassingKind::KwOnly, PassingKind::Implicit});
  auto [resultFn, resultDecl] = synthesizeMethodInStruct(
      "__init__", /*params=*/{},
      /*paramListAttrs=*/PogListAttr::get(ctx, /*numPogs=*/0, constraints),
      /*argTypes*/ {srcArgType, selfArgType},
      /*argConvs*/ {srcConv, ArgConvention::ByRefResult}, argListAttrs,
      shared.getNoneType(),
      isMove ? SpecialFunctionKind::kMoveCtor : SpecialFunctionKind::kCopyCtor);
  if (!resultFn)
    return {};
  resultDecl->resolvedness = DeclResolvedness::signature;

  // Add a unresolved EndFnOp to the end of the function. This makes the
  // function able to verify clean, even if we don't body or signature resolve
  // it.
  auto resultAtBlockEndBuilder = OpBuilder::atBlockEnd(resultFn.getBody());
  EndFnOp::create(resultAtBlockEndBuilder, resultFn.getLoc(),
                  /*unresolved=*/true);

  // TODO: Should only do this if the type is RP or small?
  resultFn.setInlineLevelAttr(
      getInlineLevelAttr(resultFn.getContext(), InlineLevel::AlwaysNoDebug));
  return resultFn;
}

/// Summarize the possible field calls without selecting a conformance witness.
/// In particular, the presence of a conditional destructor does not require
/// proving its condition here: if it is called, its signature bounds its
/// accesses. Unknown targets keep the enclosing signature conservative.
static NestedOriginAccess getFieldLifecycleAccess(ASTType type,
                                                  SpecialFunctionKind kind,
                                                  SharedState &shared) {
  // Raw MLIR fields have no lifecycle methods, they're always trivial.
  if (sugarIsa<NonStructTypeType>(type.extractMetaType()))
    return NestedOriginAccess::ReadNone;
  // Treat generic fields conservatively. TODO: get the effect from the witness.
  if (!sugarIsa<LIT::StructType>(type))
    return NestedOriginAccess::Unrestricted;

  // Verify that we have a struct; and resolve its body so we can look up
  // members.
  auto *decl = dyn_cast_if_present<StructASTDecl>(type.getDecl(shared));
  auto &resolver = shared.getDeclResolver();
  if (!decl || failed(resolver.resolveBody(*decl, decl->getLoc())))
    return NestedOriginAccess::Unrestricted;

  auto op = decl->getOp();
  // Register-passable types are always moved by bitwise copy.
  // RegisterPassableTrivial types have trivial copy and move constructors.
  if (op.isRegisterPassableTrivial() ||
      (kind == SpecialFunctionKind::kMoveCtor && op.isRegisterPassable()))
    return NestedOriginAccess::ReadNone;

  // Resolving a signature can change the lookup table.
  bool isDtor = kind == SpecialFunctionKind::kDeinit;
  auto members = llvm::to_vector(
      decl->lookupInCurrentScope(isDtor ? "__deinit__" : "__init__"));

  for (ASTDecl *member : members) {
    auto *def = dyn_cast<DefASTDecl>(member);
    if (!def)
      return NestedOriginAccess::Unrestricted;
    // Don't resolve non-special initializers to reduce resolution cycles.
    if (!isDtor && !def->mayBeSpecialInitializer())
      continue;
    // Resolve the signature to get the access contract.
    if (failed(resolver.resolveSignature(*def, def->getLoc())))
      return NestedOriginAccess::Unrestricted;
    // Skip if it's not the method we're looking for.
    if (def->getOp().getSpecialFunctionKind() != kind)
      continue;
    // Okay, we found it. Special members can't be overloaded, so we know there
    // will be at most one of them.
    return def->getOp()
        .getFuncTypeGenerator()
        .getFnOriginMetadata()
        .getNestedOriginAccessMode();
  }
  // An empty candidate set is not proof that the field has no lifecycle call.
  return NestedOriginAccess::Unrestricted;
}

/// Strengthen the signature without changing how its body is emitted.
void StructEmitter::refineSynthesizedLifecycleAccess(DefASTDecl &decl) {
  FnOp fn = decl.getOp();
  auto sig = fn.getFuncTypeGenerator();
  auto metadata = sig.getFnOriginMetadata();
  if (metadata.getNestedOriginAccess() == NestedOriginAccess::ReadNone)
    return;

  SpecialFunctionKind kind = fn.getSpecialFunctionKind();
  bool isCopy = kind == SpecialFunctionKind::kCopyCtor;
  bool isMove = kind == SpecialFunctionKind::kMoveCtor;
  assert((isCopy || isMove || kind == SpecialFunctionKind::kDeinit) &&
         "expected a synthesized lifecycle method");
  if ((isCopy || isMove) && decl.resolvedness >= DeclResolvedness::body)
    return;
  // A union's storage field does not describe the active payload's effects.
  if (structDeclOp.isUnion())
    return;

  // See if we can refine the NestedOriginAccess level.
  NestedOriginAccess access = NestedOriginAccess::ReadNone;
  for (StructFieldASTDecl *field : structDecl.getFieldDecls()) {
    auto fieldAccess =
        getFieldLifecycleAccess(field->getOp().getType(), kind, shared);
    if (fieldAccess == NestedOriginAccess::Unrestricted)
      return;
    if (fieldAccess == NestedOriginAccess::ReadOnly)
      access = fieldAccess;
  }
  if (access == metadata.getNestedOriginAccessMode())
    return; // Nothing refined.

  fn.setFuncTypeGenerator(sig.getWithBody(sig.getBody().getWithMetadata(
      metadata.getWithNestedOriginAccess(access), /*argListAttrs=*/{})));
  // The initializer references carry the old signature until rebuilt.
  if (isCopy)
    structDeclOp.setCopyInitAttr(
        fn.getBoundSymbolRef(shared.getEvaluationContext()));
  else if (isMove)
    structDeclOp.setMoveInitAttr(
        fn.getBoundSymbolRef(shared.getEvaluationContext()));
}

/// Rebind a field reference to access it through a trait downcast.
static Value rebindRefForTrait(Value fieldRef, Type fieldMLIRType,
                               TraitDeclOp traitOp, ImplicitLocOpBuilder &b) {
  assert(isa<ParamType>(fieldMLIRType) &&
         "rebindRefForTrait requires a parameterized field type");
  auto paramType = cast<ParamType>(fieldMLIRType);
  TypedAttr downcast =
      DowncastAttr::get(traitOp.getCanonicalTrait(), paramType.getParam());
  Type reboundElementType = ParamType::get(downcast);
  RefType fieldRefType = cast<RefType>(fieldRef.getType());
  return RebindOp::create(b, fieldRefType.getWithElement(reboundElementType),
                          fieldRef);
}

/// Given a function of the form
///    def __init__(out self: MyStruct, *, copy: MyStruct)
/// populate the method with the following:
///   %targetField0Ptr = lit.ref.struct.ger %self[field0]
///   %sourceField0Ptr = lit.ref.struct.ger %copy[field0]
///   copyinit_of_type_of_field0(%targetField0, %field)
LogicalResult StructEmitter::populateMoveCopy(DefASTDecl &fnDecl, bool isMove) {
  // This method body resolves the decl.
  // TODO: This is because clients are directly calling this instead of having
  // declresolution do it.
  fnDecl.resolvedness = DeclResolvedness::body;

  auto fn = fnDecl.getOp();

  // We want to populate a move but the move/copy should be a method!
  SMLoc location = fnDecl.getLoc();
  DebugInfo::DIBuilder::ScopeGuard diScopeGuard;
  if (shared.diBuilder)
    diScopeGuard = shared.diBuilder->pushScopeGuard(fn.getLocScope());

  // Start by emitting the return at the end of the function.  Closure emission
  // may have emitted stuff into the body of one of these functions and the
  // return needs to come at the end.
  auto endFn = cast<EndFnOp>(fn.getBody()->getTerminator());
  endFn.setUnresolved(false); // Body is resolved now.
  ImplicitLocOpBuilder b(fn.getLoc(), endFn);
  IREmitter::emitNormalReturn(b, Value(), /*emitEndFunc=*/false);

  // Generate the copy/moves of all of the elements, emit this at the start of
  // the function so it is ahead of whatever closure emission might generate.
  b = ImplicitLocOpBuilder::atBlockBegin(fn.getLoc(), fn.getBody());
  // Use fnDecl (not structDecl) so emitConstructorCall resolves overloads in
  // the fn's scope, where where-clause constraints are visible as assumptions.
  IREmitter emitter(fnDecl, b);

  assert(fn.getNumArguments() == 2 &&
         "copy and move functions should have two arguments");
  Value existingArg = fn.getBody()->getArgument(0);
  Value selfArg = fn.getBody()->getArgument(1);

  // The calling convention, not the access contract, allows a direct transfer.
  if (structDeclOp.isRegisterPassableTrivial()) {
    Value value = LIT::RefLoadOp::create(b, existingArg);
    RefStoreOp::create(b, value, selfArg);
    return success();
  }
  if (isMove && structDeclOp.isRegisterPassable()) {
    Value value = LoadConsumeOp::create(b, b.getLoc(), existingArg);
    RefStoreOp::create(b, value, selfArg);
    return success();
  }

  // Otherwise, invoke the copy/move ctors fieldwise as appropriate.
  bool isImplicitlyCopyableStruct =
      structDecl.getSelfType().isImplicitlyCopyable(structDecl.getLoc(), shared,
                                                    fnDecl);
  TypedAttr bodyAssumptions = buildAssumptions(
      fn.getFuncTypeGenerator().getParamListAttrs().getBodyConstraints(),
      fn.getContext());

  for (StructFieldASTDecl *fieldDecl : structDecl.getFieldDecls()) {
    StructFieldOp fieldOp = fieldDecl->getOp();
    ASTType fieldType = fieldOp.getType();

    SMLoc fieldLoc = fieldDecl->getLoc();
    if (failed(getDeclResolver().resolveSignature(*fieldDecl, fieldLoc)))
      return failure();

    auto *evalCtx = &shared.getEvaluationContext();
    auto targetFieldOp = RefStructGEROp::create(b, selfArg, fieldOp, evalCtx);
    Value srcFieldOp = RefStructGEROp::create(b, existingArg, fieldOp, evalCtx);

    // Set to the resolved trait when the field requires a conditional
    // conformance (i.e. a where-clause constraint proves the field's type
    // parameter conforms to the required trait).  Null otherwise.
    TraitDeclOp conditionalTraitOp;

    if (isMove) {
      // The move constructor can work with movable (preferably) or implicitly
      // copyable (as a fallback) types.
      if (!fieldType.isMovable(fieldLoc, shared, fnDecl) &&
          !fieldType.isImplicitlyCopyable(fieldLoc, shared, fnDecl)) {
        conditionalTraitOp = fieldConditionallyConformsToBuiltin(
            fieldType, "Movable", shared, structDecl, bodyAssumptions);
        if (!conditionalTraitOp)
          return emitError(fieldLoc)
                 << "cannot synthesize move constructor because field '"
                 << fieldOp.getName()
                 << "' has non-movable and non-implicitly-copyable type "
                 << fieldType;
      }
    } else {
      // We only synthesize copy ctor for `ImplicitlyCopyable` object iff all
      // its fields are `ImplicitlyCopyable`. That is, we won't synthesize for
      // the following struct:
      // ```
      // struct T(ImplicitlyCopyable):
      //   var f: some Copyable
      // ```
      if (!fieldType.isCopyable(fieldLoc, shared, isImplicitlyCopyableStruct,
                                fnDecl)) {
        conditionalTraitOp = fieldConditionallyConformsToBuiltin(
            fieldType,
            isImplicitlyCopyableStruct ? "ImplicitlyCopyable" : "Copyable",
            shared, structDecl, bodyAssumptions);
        if (!conditionalTraitOp) {
          return emitError(fieldLoc)
                 << "cannot synthesize "
                 << (isImplicitlyCopyableStruct ? "implicit " : "")
                 << "copy constructor because field '" << fieldOp.getName()
                 << "' has non-"
                 << (isImplicitlyCopyableStruct ? "implicitly-" : "")
                 << "copyable type " << fieldType;
        }
      }
    }

    if (conditionalTraitOp) {
      Value reboundTarget = rebindRefForTrait(targetFieldOp, fieldType.mlirType,
                                              conditionalTraitOp, b);
      Value reboundSrc = rebindRefForTrait(srcFieldOp, fieldType.mlirType,
                                           conditionalTraitOp, b);

      SyntheticNode expr(location);
      if (isMove) {
        CValue reboundMoveSrc = CValue(MRValue(reboundSrc));
        emitter.emitStoreToLValue({reboundMoveSrc, &expr},
                                  MLValue(reboundTarget), EC_SynthesizedMethod);
      } else {
        CValue reboundCopySrc = CValue(MBValue(reboundSrc));
        ExprDest dest(MLValue(reboundTarget), EC_SynthesizedMethod);
        ASTType refinedFieldType(
            cast<RefType>(reboundTarget.getType()).getElementType());
        CallOperands operands(CallSyntax::kImplicitCopyCtor, &expr,
                              std::move(dest));
        operands.add(StringAttr::get(shared.getContext(), "copy"),
                     {reboundCopySrc, &expr}, ArgUnpackStyle::kKeyword);
        emitter.emitConstructorCall(refinedFieldType, std::move(operands));
      }
      continue;
    }

    CValue src =
        isMove ? CValue(MRValue(srcFieldOp)) : CValue(MBValue(srcFieldOp));

    SyntheticNode expr(location);
    if (!isMove) {
      // If this a copy constructor and the field is only `Copyable` but not
      // implicitly copyable, generate the explicit call to copy ctor so
      // the rest of the compiler doesn't have to know about explicit copying.
      // We only do this when not-implicitly copyable so we don't have to deal
      // with the MLIR types.
      if (!isImplicitlyCopyableStruct &&
          !fieldType.isImplicitlyCopyable(fieldLoc, shared, fnDecl)) {
        // Invoke `T(*, copy: Self)`.
        ExprDest dest(MLValue(targetFieldOp), EC_SynthesizedMethod);
        CallOperands operands(CallSyntax::kImplicitCopyCtor, &expr,
                              std::move(dest));
        operands.add(StringAttr::get(shared.getContext(), "copy"), {src, &expr},
                     ArgUnpackStyle::kKeyword);
        (void)emitter.emitConstructorCall(fieldType, std::move(operands));
        continue;
      }
    }
    emitter.emitStoreToLValue({src, &expr}, MLValue(targetFieldOp),
                              EC_SynthesizedMethod);
  }

  GeneratorAttr ref = fn.getBoundSymbolRef(shared.getEvaluationContext());
  if (isMove)
    structDeclOp.setMoveInitAttr(ref);
  else
    structDeclOp.setCopyInitAttr(ref);
  return success();
}

std::optional<ValueInfo> ValueInfo::lookupExisting(ASTDecl &structDecl) {
  auto &shared = structDecl.getShared();
  ValueInfo result;
  auto find = [&](StringRef name, SpecialFunctionKind kind,
                  FnOp &member) -> LogicalResult {
    LookupResult lookupResult =
        shared.lookupAndResolveDecl(name, structDecl.getLoc(), structDecl,
                                    /*searchParentScopes=*/false);
    if (!lookupResult.isSuccess())
      return success();
    for (ASTDecl *decl : lookupResult.getIfSuccess()) {
      if (auto *fnDecl = dyn_cast<DefASTDecl>(decl))
        if (SpecialFunctionKind(fnDecl->getOp().getSpecialFnKind()) == kind)
          member = fnDecl->getOp();
    }

    return success();
  };
  if (failed(find("__deinit__", SpecialFunctionKind::kDeinit, result.del)))
    return {};
  if (failed(
          find("__init__", SpecialFunctionKind::kCopyCtor, result.copyctor)) ||
      failed(find("__init__", SpecialFunctionKind::kMoveCtor, result.movector)))
    return {};

  return result;
}

/// Synthesize an unresolved alias into the struct with the specified name .
AliasASTDecl *StructEmitter::synthesizeUnresolvedAlias(StringRef name) {
  auto paramDecl =
      ParamDeclAttr::get(name, LIT::UnresolvedType::get(getContext()));

  auto builder = ImplicitLocOpBuilder::atBlockEnd(
      structDeclOp.getLoc(), &structDeclOp.getFields().front());
  auto declOp = AliasDeclOp::create(builder, paramDecl);

  // Create an ASTDecl so it can be resolved with name lookup.
  auto &aliasDecl = cast<AliasASTDecl>(getDeclResolver().addDecl(
      declOp, structDecl.getLoc(), StringAttr::get(getContext(), name),
      &structDecl, LexerCursor(), LexerCursor(), /*indentation=*/0));
  aliasDecl.resolvedness = DeclResolvedness::unparsed;
  return &aliasDecl;
}

TypedAttr StructEmitter::populateSpecialFnIsTrivial(SpecialFunctionKind kind) {
  StringRef traitName;
  switch (kind) {
  case SpecialFunctionKind::kDeinit:
    traitName = "Deinitable";
    break;
  case SpecialFunctionKind::kCopyCtor:
    traitName = "Copyable";
    break;
  case SpecialFunctionKind::kMoveCtor:
    traitName = "Movable";
    break;
  default:
    llvm_unreachable("unknown synthesized alias");
  }

  IREmitter emitter(structDecl, EC_AliasValue);
  auto emitBoolAttr = [&](TypedAttr v) -> TypedAttr {
    SyntheticNode node(structDecl.getLoc());
    return getCanonicalAttr(
        emitter.emitBool({v, &node}, EC_OperatorOperandValue).getIfPValue());
  };

  StringRef spName =
      kind == SpecialFunctionKind::kDeinit ? "__deinit__" : "__init__";
  LookupResult spDecls =
      shared.lookupAndResolveDecl(spName, structDecl.getLoc(), structDecl,
                                  /*searchParentScope=*/false);
  if (spDecls.isErroneous())
    return nullptr;
  for (ASTDecl *decl : spDecls.getIfSuccess()) {
    auto *fnDecl = dyn_cast<DefASTDecl>(decl);
    if (!fnDecl)
      continue;
    auto fnOp = fnDecl->getOp();
    if (fnOp.getSpecialFunctionKind() == kind) {
      // A user implementation is nontrivial. Use a scalar constant so
      // forming the witness does not resolve Bool's initializers.
      if (!decl->getCursor().isInvalid())
        return emitBoolAttr(SIMDAttr::getScalarBool(getContext(), false));
      if (kind == SpecialFunctionKind::kMoveCtor &&
          structDeclOp.isRegisterPassable())
        return emitBoolAttr(SIMDAttr::getScalarBool(getContext(), true));
    }
  }

  auto getScalarBool = [&](CValue value) -> PValue {
    SyntheticNode node(structDecl.getLoc());
    PValue i1 = emitter.emitScalarBool({value, &node}, EC_OperatorOperandValue)
                    .getIfPValue();
    // The expression is compiler synthesized, sugar is not very useful.
    return getCanonicalAttr(i1);
  };

  TraitASTDecl *traitDecl =
      shared.lookupBuiltinTrait(traitName, structDecl.getLoc());
  auto witnessName = StringAttr::get(
      getContext(), SpecialFunctionInfo::getIsTrivialFlagName(kind));
  auto traitSymbol = TraitSymbolAttr::get(traitDecl->getSymbolRef());

  ASTType boolType =
      shared.lookupBuiltinType("Bool", structDecl, structDecl.getLoc());
  PValue ret = SIMDAttr::getScalarBool(emitter.getContext(), true);
  for (StructFieldASTDecl *fieldDecl : structDecl.getFieldDecls()) {
    SMLoc fieldLoc = fieldDecl->getLoc();
    if (failed(getDeclResolver().resolveSignature(*fieldDecl, fieldLoc)))
      return nullptr;

    ASTType fieldType = fieldDecl->getOp().getType();
    // Raw MLIR fields have no lifecycle witnesses.
    if (!fieldType.getDecl(shared))
      continue;

    TypedAttr fieldIsTrivial =
        getScalarBool(shared.getEvaluationContext().getAndFold<GetWitnessAttr>(
            PValue(fieldType), traitSymbol, witnessName, boolType));
    // Relying on POC::And for folding.
    ret = ParamOperatorAttr::get(POC::And, ret, fieldIsTrivial);
  }
  // convert from scalar<bool> to Bool.
  return emitBoolAttr(ret);
}

//===----------------------------------------------------------------------===//
// Union synthesis
//===----------------------------------------------------------------------===//
//
// The compiler declares a union's metadata, storage and case constructors.
// Their implementations live in `std.builtin._enum`, found by module path.
//
//     union Token(Copyable):
//         case eof()
//         case ident(String)
//         case span(Int, Int)
//
// generates these members, with `Token` conforming to `__Union`:
//
//     comptime _enum_case_names = ["eof", "ident", "span"]
//     comptime _enum_case_types = [Tuple[], Tuple[String], Tuple[Int, Int]]
//     var __union_storage: __UnionStorage[
//         Tuple[], Tuple[String], Tuple[Int, Int]
//     ]
//     @staticmethod
//     def eof() -> Token:
//         return Token.__enum_init[0]()
//     @staticmethod
//     def ident(var payload0: String) -> Token:
//         return Token.__enum_init[1](payload0^)
//     @staticmethod
//     def span(var payload0: Int, var payload1: Int) -> Token:
//         return Token.__enum_init[2](payload0^, payload1^)
//
// `__UnionStorage` holds the tuple payloads in a `!kgen.untagged_union`
// and the active case's index in a separate `tag` field. Its lifecycle
// methods operate on the active payload. Ordinary struct synthesis handles
// the union's lifecycle through that single storage field.
//
// `__Union` supplies initialization and access defaults. Matching and derived
// traits read the metadata through EnumLike. `checkEnumMemberNames` and
// `checkEnumCaseName` reserve those names.
//
// An `enum` conforms to `__Enum` and stores only its scalar tag in
// `__enum_storage`. Each case is a `comptime` value initialized by
// `__enum_init[index]()`, and its metadata lists `Tuple[]` as its payload.

static constexpr StringLiteral kEnumStorageFieldName = "__enum_storage";
static constexpr StringLiteral kUnionStorageFieldName = "__union_storage";
static constexpr StringLiteral kEnumCaseNamesName = "_enum_case_names";
static constexpr StringLiteral kEnumCaseTypesName = "_enum_case_types";
static constexpr StringLiteral kEnumDiscriminantName = "_get_enum_discriminant";
static constexpr StringLiteral kEnumPayloadName = "_unsafe_get_enum_payload";
static constexpr StringLiteral kEnumInitName = "__enum_init";
static constexpr StringLiteral kEnumStorageGetterName = "__get_enum_storage";
static constexpr StringLiteral kEnumIsExhaustiveName = "_enum_is_exhaustive";

ASTDecl *LIT::lookupEnumSupportDecl(SharedState &shared, StringRef name,
                                    SMLoc loc) {
  if (shared.hasBuiltinModule()) {
    ModuleASTDecl &module = shared.importModule(
        {"std", "builtin", "_enum"}, /*currentPackage=*/nullptr, loc);
    LookupResult result = shared.lookupAndResolveDecl(
        name, loc, module, /*searchParentScopes=*/false);
    if (result.isSuccess() && result.getIfSuccess().size() == 1)
      return result.getIfSuccess().front();
  }
  shared.emitError(loc) << "internal error: enums require '" << name
                        << "' from 'std.builtin._enum'";
  return nullptr;
}

/// Return the `EnumLike` trait, emitting an error if it is missing.
static TraitASTDecl *lookupEnumLikeTrait(SharedState &shared, SMLoc loc) {
  TraitASTDecl *traitDecl = shared.lookupEnumLikeTrait(loc);
  if (!traitDecl)
    shared.emitError(loc) << "internal error: enums require 'EnumLike' from "
                             "'std.builtin._enum'";
  return traitDecl;
}

/// Return the cases of `structOp`, in declaration order.
static auto getEnumCases(StructDeclOp structOp) {
  return structOp.getFields().getOps<EnumCaseOp>();
}

/// Return the index of the case of `structOp` named `name` and its op, if any.
static std::optional<std::pair<size_t, EnumCaseOp>>
lookupEnumCase(StructDeclOp structOp, StringRef name) {
  for (auto [idx, caseOp] : llvm::enumerate(getEnumCases(structOp)))
    if (caseOp.getName() == name)
      return std::make_pair(idx, caseOp);
  return std::nullopt;
}

/// Return the types listed in the declaration of `caseOp`: `[Int, Int]` for
/// `case span(Int, Int)`, where `_enum_case_types` has `Tuple[Int, Int]`.
static SmallVector<Type> getCasePayloadTypes(EnumCaseOp caseOp) {
  assert(caseOp.getPayloadTypesAttr() &&
         "an enum is synthesized only once every case has resolved");
  auto types = caseOp.getPayloadTypesAttr().getAsValueRange<TypeAttr>();
  return SmallVector<Type>(types.begin(), types.end());
}

LogicalResult StructEmitter::synthesizeEnumCaseConstructor(
    StringRef caseName, ArrayRef<Type> payload, SMLoc caseLoc,
    DocStringAttr docString) {
  MLIRContext *ctx = getContext();
  SMLoc loc = structDecl.getLoc();
  ASTType selfType = structDecl.getSelfType();
  SmallVector<Type> argTypes;
  SmallVector<ArgConvention> argConventions;
  SmallVector<StringAttr> argNames;
  SmallVector<PassingKind> argPassingKinds;
  for (auto [eltIndex, eltType] : llvm::enumerate(payload)) {
    std::string argName = ("payload" + Twine(eltIndex)).str();
    argTypes.push_back(
        ASTType(eltType).getRefForArgument(argName, /*isMut=*/true));
    argConventions.push_back(ArgConvention::OwnedMem);
    argNames.push_back(StringAttr::get(ctx, argName));
    argPassingKinds.push_back(PassingKind::PosOnly);
  }
  Type resultType = selfType;
  if (!selfType.isRegisterPassable(loc, shared)) {
    resultType = shared.getNoneType();
    argTypes.push_back(
        selfType.getRefForArgument("__result__", /*isMut=*/true));
    argConventions.push_back(ArgConvention::ByRefResult);
    argNames.push_back(StringAttr::get(ctx, "__result__"));
    argPassingKinds.push_back(PassingKind::Implicit);
  }
  // Located at the case, for diagnostics, debug info and doc strings.
  ImplicitLocOpBuilder builder = ImplicitLocOpBuilder::atBlockEnd(
      shared.translateLocation(caseLoc), &structDeclOp.getFields().front());
  auto [fn, fnDecl] = synthesizeFunction(
      structDecl, caseName, /*params=*/{}, PogListAttr::get(ctx), argTypes,
      argConventions, PogListAttr::get(ctx, argNames, argPassingKinds),
      resultType, SpecialFunctionKind::kNormal, caseLoc, builder, FnEffects(),
      /*suffix=*/"", /*synthetic=*/true, InlineLevel::AlwaysNoDebug);
  if (!fn)
    return emitError(caseLoc)
           << "internal error: could not synthesize enum case '" << caseName
           << "'";
  fn.setIsStatic(true);
  fn.setDocStringAttr(docString);
  fnDecl->resolvedness = DeclResolvedness::signature;
  auto atEnd = OpBuilder::atBlockEnd(fn.getBody());
  EndFnOp::create(atEnd, fn.getLoc(), /*unresolved=*/true);
  return success();
}

/// Collect the names of the members `traitDecl` and the traits it refines
/// declare. Names only: resolving a member here could start a resolution cycle
/// while an enum body is being checked.
static LogicalResult
collectTraitMemberNames(TraitASTDecl &traitDecl, SMLoc loc,
                        SmallVectorImpl<StringRef> &names) {
  SharedState &shared = traitDecl.getShared();
  // The canonical trait lists the trait and every trait it refines.
  for (TraitSymbolAttr symbol :
       traitDecl.getOp().getCanonicalTrait().getSymbols()) {
    auto *refined = dyn_cast_if_present<TraitASTDecl>(
        shared.resolveAndGetTypeDecl(symbol.getSymbol(), loc));
    if (!refined || failed(shared.getDeclResolver().resolveBody(*refined, loc)))
      return failure();
    for (const auto &[name, decls] : refined->getDeclsInScope())
      if (llvm::any_of(decls,
                       [](ASTDecl *decl) {
                         return isa<DefASTDecl, AliasASTDecl>(decl);
                       }) &&
          !llvm::is_contained(names, name.getValue()))
        names.push_back(name.getValue());
  }
  return success();
}

/// Collect the names reserved for the members synthesized for every enum or
/// union: those the support trait and the traits it refines declare, and the
/// storage field, which body resolution adds. The names come from the
/// support trait, so a member added there is reserved here too.
/// `_enum_is_exhaustive` is left out: it may be declared to open the enum.
static LogicalResult
collectEnumOrUnionReservedNames(StructASTDecl &enumDecl, SMLoc loc,
                                SmallVectorImpl<StringRef> &names) {
  SharedState &shared = enumDecl.getShared();
  StringRef supportTraitName = enumDecl.getOp().isEnum() ? "__Enum" : "__Union";
  ASTDecl *supportDecl = lookupEnumSupportDecl(shared, supportTraitName, loc);
  if (!supportDecl)
    return failure();
  auto *supportTrait = dyn_cast_if_present<TraitASTDecl>(supportDecl);
  if (!supportTrait) {
    shared.emitError(loc) << "internal error: '" << supportTraitName
                          << "' in 'std.builtin._enum' must be a trait";
    return failure();
  }
  if (failed(collectTraitMemberNames(*supportTrait, loc, names)))
    return failure();
  names.push_back(enumDecl.getOp().isEnum() ? kEnumStorageFieldName
                                            : kUnionStorageFieldName);
  if (auto it = llvm::find(names, kEnumIsExhaustiveName); it != names.end())
    names.erase(it);
  return success();
}

LogicalResult LIT::checkEnumCaseName(StructASTDecl &enumDecl,
                                     StringRef caseName, SMLoc caseLoc) {
  SharedState &shared = enumDecl.getShared();
  // The member a case generates must not collide with a synthesized,
  // `__Enum`-provided or `EnumLike` member.
  const StringRef synthesizedNames[] = {enumDecl.getOp().isEnum()
                                            ? kEnumStorageFieldName
                                            : kUnionStorageFieldName,
                                        kEnumCaseNamesName,
                                        kEnumCaseTypesName,
                                        kEnumDiscriminantName,
                                        kEnumPayloadName,
                                        kEnumInitName,
                                        kEnumStorageGetterName};
  ASTDecl *enumLikeDecl = lookupEnumLikeTrait(shared, caseLoc);
  if (!enumLikeDecl ||
      failed(shared.getDeclResolver().resolveBody(*enumLikeDecl, caseLoc)))
    return failure();
  if (llvm::is_contained(synthesizedNames, caseName) ||
      !enumLikeDecl->lookupInCurrentScope(caseName).empty()) {
    shared.emitError(caseLoc) << "invalid redefinition of '" << caseName << "'";
    return failure();
  }
  // Nor with a member the support trait reserves. A case generates a member
  // of its own name, and one that collides with the trait fails conformance
  // checking with an error that does not name the case.
  SmallVector<StringRef> reservedNames;
  if (failed(collectEnumOrUnionReservedNames(enumDecl, caseLoc, reservedNames)))
    return failure();
  if (llvm::is_contained(reservedNames, caseName)) {
    shared.emitError(caseLoc)
        << "'" << caseName << "' is synthesized for "
        << getEnumOrUnionNoun(enumDecl.getOp()) << "s and cannot be declared";
    return failure();
  }
  // Nor with a member written in the enum.
  ArrayRef<ASTDecl *> existing = enumDecl.lookupInCurrentScope(caseName);
  if (existing.empty())
    return success();
  auto diag = shared.emitError(caseLoc)
              << getEnumOrUnionNoun(enumDecl.getOp()) << " case '" << caseName
              << "' conflicts with a member of the same name";
  diag.attachNote(existing.front()->getLoc()) << "member declared here";
  return failure();
}

/// Report every member written in `enumDecl` whose name is that of a member
/// synthesized for every enum or union; failure if there was one.
static LogicalResult checkEnumMemberNames(StructASTDecl &enumDecl) {
  SharedState &shared = enumDecl.getShared();
  StringRef noun = getEnumOrUnionNoun(enumDecl.getOp());
  SMLoc loc = enumDecl.getLoc();
  // Every reserved name must be free: the members a user writes live in the
  // same scope.
  SmallVector<StringRef> undeclarableNames;
  if (failed(collectEnumOrUnionReservedNames(enumDecl, loc, undeclarableNames)))
    return failure();
  bool hasConflict = false;
  for (StringRef name : undeclarableNames) {
    for (ASTDecl *existing : enumDecl.lookupInCurrentScope(name)) {
      shared.emitError(existing->getLoc())
          << "'" << name << "' is synthesized for " << noun
          << "s and cannot be declared";
      hasConflict = true;
    }
  }
  return failure(hasConflict);
}

/// Compute the values of `enumDecl`'s `_enum_case_names` and
/// `_enum_case_types`, in that order, from its case ops. Every payload is a
/// `Tuple`, including `Tuple[]` for a case without a payload.
static FailureOr<std::pair<ParamListAttr, ParamListAttr>>
computeEnumCaseNamesAndTypes(ASTDecl &enumDecl, ArrayRef<EnumCaseOp> cases,
                             TraitType anyTypeTrait) {
  MLIRContext *ctx = enumDecl.getShared().getContext();
  SMLoc loc = enumDecl.getLoc();
  IREmitter emitter(enumDecl, EC_Type);
  SyntheticNode node(loc);
  SmallVector<TypedAttr> nameValues, typeValues;
  for (EnumCaseOp caseOp : cases) {
    nameValues.push_back(
        StringAttr::get(caseOp.getName(), StringType::get(ctx)));
    SmallVector<Type> payload = getCasePayloadTypes(caseOp);
    ASTType payloadType = emitter.getBuiltinTupleInstantiation(loc, payload);
    if (!payloadType)
      return failure();
    PValue asAnyType = emitter.emitMetaTypeToTraitConversion(
        {CValue(payloadType.mlirType), &node}, anyTypeTrait);
    if (!asAnyType)
      return failure();
    typeValues.push_back(asAnyType.get());
  }
  return std::make_pair(
      ParamListAttr::get(nameValues, ParamListType::get(StringType::get(ctx))),
      ParamListAttr::get(typeValues, ParamListType::get(anyTypeTrait)));
}

LogicalResult StructEmitter::synthesizeEnumOrUnionCaseListsAndStorage(
    ParamListAttr caseNames, ParamListAttr caseTypes) {
  SMLoc loc = structDecl.getLoc();
  ASTType storageType;
  if (caseNames.getValues().empty()) {
    // An enum or union without cases has no values, so it stores no
    // discriminant and no payload: an untagged union of no members.
    storageType =
        KGEN::UntaggedUnionType::get(structDeclOp.getContext(), caseTypes);
  } else if (structDeclOp.isEnum()) {
    // An enum stores only its discriminant, of type `__EnumTag[<case count>]`.
    ASTType tagType = shared.getBuiltinEnumType(loc, "__EnumTag");
    if (!tagType)
      return failure();
    IREmitter emitter(structDecl, EC_AliasValue);
    CValue numCases =
        emitter.emitInt(caseNames.getValues().size(), loc, EC_AliasValue);
    PValue count = numCases ? numCases.getIfPValue() : PValue();
    if (!count)
      return failure();
    SyntheticNode tag(loc, PValue(tagType));
    SyntheticNode countNode(loc, count);
    Operand parameter(&countNode, loc, ArgUnpackStyle::kPositional);
    SubscriptNode storage(&tag, loc, parameter, loc);
    storageType = emitter.emitExprType(&storage, TypeStrictness::kConcrete);
    if (!storageType)
      return failure();
  } else {
    ASTDecl *storageDecl = lookupEnumSupportDecl(shared, "__UnionStorage", loc);
    if (!storageDecl)
      return failure();
    auto *storageStruct = dyn_cast<StructASTDecl>(storageDecl);
    if (!storageStruct)
      return emitError(loc) << "internal error: '__UnionStorage' in "
                               "'std.builtin._enum' is not a struct";
    storageType = storageStruct->getOp().bindAllReferences(
        &shared.getEvaluationContext(), {caseTypes});
  }
  ImplicitLocOpBuilder builder = ImplicitLocOpBuilder::atBlockEnd(
      structDeclOp.getLoc(), &structDeclOp.getFields().front());
  auto addAlias = [&](StringRef name, TypedAttr value) {
    auto aliasOp =
        AliasDeclOp::create(builder, ParamDeclAttr::get(name, value.getType()));
    aliasOp.setValueAttr(value);
    aliasOp.setHasDocHiddenDecorator(true);
    getDeclResolver().addFullyResolvedDecl(
        aliasOp.getOperation(), StringAttr::get(structDecl.getContext(), name),
        loc, &structDecl);
  };
  addAlias(kEnumCaseNamesName, caseNames);
  addAlias(kEnumCaseTypesName, caseTypes);

  StringRef storageName =
      structDeclOp.isEnum() ? kEnumStorageFieldName : kUnionStorageFieldName;
  auto storageField =
      StructFieldOp::create(builder, storageName, storageType.mlirType);
  storageField.setIsDocHidden(true);
  getDeclResolver().addFullyResolvedDecl(
      storageField.getOperation(),
      StringAttr::get(structDecl.getContext(), storageName), loc, &structDecl);
  return success();
}

LogicalResult StructEmitter::synthesizeEnumMembers() {
  SMLoc loc = structDecl.getLoc();
  SmallVector<EnumCaseOp> cases = llvm::to_vector(getEnumCases(structDeclOp));
  // An enum or union with errors gets no members: a case that failed to
  // resolve has no payload types, and the members would only add follow-on
  // errors.
  if (structDecl.isErroneous() || llvm::any_of(cases, [](EnumCaseOp caseOp) {
        return !caseOp.getPayloadTypesAttr();
      }))
    return failure();
  // A case's members are located at the case.
  SmallVector<SMLoc> caseLocs = llvm::map_to_vector(cases, [&](EnumCaseOp op) {
    return shared.diags.convertLocToSMLoc(op.getLoc());
  });

  if (failed(checkEnumMemberNames(structDecl)))
    return failure();

  TraitType anyTypeTrait = shared.lookupBuiltinTraitType("AnyType", loc);
  if (!anyTypeTrait)
    return failure();

  FailureOr<std::pair<ParamListAttr, ParamListAttr>> lists =
      computeEnumCaseNamesAndTypes(structDecl, cases, anyTypeTrait);
  if (failed(lists))
    return failure();
  auto [caseNames, caseTypes] = *lists;
  if (failed(synthesizeEnumOrUnionCaseListsAndStorage(caseNames, caseTypes)))
    return failure();
  // The case op is unlisted, so its doc string reaches doc validation and doc
  // generation only through the member synthesized for it.
  for (auto [caseOp, caseLoc] : llvm::zip_equal(cases, caseLocs)) {
    StringRef caseName = caseOp.getName();
    if (structDeclOp.isEnum()) {
      AliasASTDecl *aliasDecl = synthesizeUnresolvedAlias(caseName);
      aliasDecl->setLoc(caseLoc);
      AliasDeclOp aliasOp = aliasDecl->getOp();
      aliasOp->setLoc(caseOp.getLoc());
      aliasOp.setDocStringAttr(caseOp.getDocStringAttr());
      continue;
    }
    SmallVector<Type> payload = getCasePayloadTypes(caseOp);
    if (failed(synthesizeEnumCaseConstructor(caseName, payload, caseLoc,
                                             caseOp.getDocStringAttr())))
      return failure();
  }
  return success();
}

/// Return `caseIndex` as a compile-time `Int`, the value for the `id`
/// parameter of `__enum_init`.
static TypedAttr getEnumCaseIndexValue(IREmitter &emitter, size_t caseIndex,
                                       const ExprNode *node) {
  TypedAttr indexAttr =
      IntegerAttr::get(IndexType::get(emitter.getContext()), caseIndex);
  CValue index = emitter.emitInt(ASTExprAnd<PValue>{PValue(indexAttr), node},
                                 EC_CallParamValue);
  if (!index || !index.getIfPValue())
    return {};
  return index.getIfPValue().get();
}

/// Emit the call `Self.__enum_init[caseIndex](operands...)`, the constructor of
/// case `caseIndex` taking the payload's elements. As for the same call written
/// in Mojo, the enum's own parameters come from `selfType`, and the element
/// types and the pack's origins are inferred from the operands.
static CValue emitEnumInitCall(IREmitter &emitter, ASTDecl &enumDecl,
                               ASTType selfType, size_t caseIndex,
                               CallOperands &&operands, const ExprNode *node) {
  auto fail = [&]() -> CValue {
    operands.dest.resetForError(emitter);
    return {};
  };
  TypedAttr indexValue = getEnumCaseIndexValue(emitter, caseIndex, node);
  if (!indexValue)
    return fail();
  OverloadSet overloads =
      OverloadSet::lookup(enumDecl, selfType, kEnumInitName, node,
                          CallSyntax::kMethodCallSynthetic);
  if (!overloads) {
    emitter.shared.emitError(node->getLoc())
        << "internal error: enum has no '" << kEnumInitName
        << "' member from '__Enum'";
    return fail();
  }
  overloads.explicitParamBindings.add(node, PValue(indexValue));
  return overloads.emitCall(std::move(operands), emitter);
}

/// Whether a written `_enum_is_exhaustive` of `enumDecl` fails conformance
/// to `EnumLike` (e.g. it is not a `Bool`); it is the only member of that
/// conformance a user can write. The conformance reports the error.
static bool enumExhaustiveDeclFailedConformance(StructASTDecl &enumDecl,
                                                SMLoc loc) {
  SharedState &shared = enumDecl.getShared();
  ASTDecl *enumLikeDecl = lookupEnumLikeTrait(shared, loc);
  if (!enumLikeDecl)
    return false;
  ConformanceASTDecl *conformanceDecl = enumDecl.lookupConformance(
      TraitSymbolAttr::get(enumLikeDecl->getSymbolRef()));
  if (!conformanceDecl)
    return false;
  return failed(resolveConformanceMember(
      *conformanceDecl,
      StringAttr::get(shared.getContext(), kEnumIsExhaustiveName)));
}

LogicalResult StructEmitter::populateEnumCaseConstructor(DefASTDecl &fnDecl) {
  FnOp fn = fnDecl.getOp();
  // The enum's own errors are already diagnosed, and the `EnumLike`
  // conformance reports a wrong `_enum_is_exhaustive`.
  if (structDecl.isErroneous() ||
      enumExhaustiveDeclFailedConformance(structDecl, fnDecl.getLoc()))
    return failure();
  StringRef name = fn.getDeclName().getValue();
  auto enumCase = lookupEnumCase(structDeclOp, name);
  if (!enumCase)
    return emitError(fn.getLoc())
           << "internal error: '" << name << "' is not an enum case";

  DebugInfo::DIBuilder::ScopeGuard diScopeGuard;
  if (shared.diBuilder)
    diScopeGuard = shared.diBuilder->pushScopeGuard(fn.getLocScope());
  Block *body = fn.getBody();
  body->clear(); // Remove the unresolved lit.end_fn.
  ImplicitLocOpBuilder builder =
      ImplicitLocOpBuilder::atBlockBegin(fn.getLoc(), body);
  IREmitter emitter(fnDecl, builder);
  SyntheticNode node(fnDecl.getLoc());

  // The arguments are the payload's elements, then the result slot when the
  // enum is not register passable; the elements are passed on to
  // `Self.__enum_init[case]`.
  auto argConventions = fn.getFuncTypeGenerator().getArgConventions();
  bool hasResultSlot = !argConventions.empty() &&
                       argConventions.back() == ArgConvention::ByRefResult;
  ExprDest dest = hasResultSlot ? ExprDest(MLValue(body->getArguments().back()),
                                           EC_ReturnValue)
                                : ExprDest(EC_ReturnValue);
  CallOperands operands(CallSyntax::kMethodCallSynthetic, &node,
                        std::move(dest));
  for (Value arg : body->getArguments().drop_back(hasResultSlot))
    operands.add({MRValue(arg), &node});
  CValue result =
      emitEnumInitCall(emitter, structDecl, structDecl.getSelfType(),
                       enumCase->first, std::move(operands), &node);
  if (!result)
    return failure();
  Value returnValue;
  if (!hasResultSlot) {
    SRValue regResult = emitter.emitSRValue({result, &node}, EC_ReturnValue);
    if (!regResult)
      return failure();
    returnValue = regResult;
  }
  emitter.emitNormalReturn(fn.getLoc(), returnValue);
  return success();
}

/// Builds the scalar enum's tag directly so signatures can inspect it without
/// executing a constructor call. Union cases still require that call.
static TypedAttr buildEnumCaseConstant(StructDeclOp enumOp, ASTType enumType,
                                       size_t caseIndex, SMLoc loc,
                                       SharedState &shared) {
  StructFieldOp storage = *enumOp.getFieldDecls().begin();
  ASTType storageType = storage.getType();
  ASTDecl *scalarDecl = storageType.getDecl(shared);
  if (!scalarDecl)
    return {};
  LookupResult lookup = shared.lookupAndResolveDecl(
      "_mlir_value", loc, *scalarDecl, /*searchParentScopes=*/false);
  auto fields = lookup.getIfSuccess();
  if (fields.size() != 1)
    return {};
  auto *field = dyn_cast_if_present<StructFieldASTDecl>(fields.front());
  if (!field)
    return {};

  StructFieldOp raw = field->getOp();
  auto scalar = sugarCast<LIT::StructType>(storageType.mlirType);
  ParameterEvaluator evaluator(raw.getParentOp().getInputParams(),
                               scalar.getParamValues());
  Type rawType = evaluator.getReboundType(raw.getType());
  auto simd = sugarDynCastIfPresent<SIMDType>(rawType);
  if (!simd)
    return {};
  TypedAttr tag =
      ParamOperatorAttr::getRebind(SIMDAttr::get(caseIndex, simd), rawType);
  auto boxed = LITStructAttr::get({{raw.getNameAttr(), tag}}, scalar);
  return LITStructAttr::get({{storage.getNameAttr(), boxed}},
                            sugarCast<LIT::StructType>(enumType.mlirType));
}

LogicalResult StructEmitter::resolveEnumCaseAlias(AliasASTDecl &aliasDecl) {
  AliasDeclOp aliasOp = aliasDecl.getOp();
  StringRef name = aliasOp.getDeclName();
  auto enumCase = lookupEnumCase(structDeclOp, name);
  if (!enumCase || !getCasePayloadTypes(enumCase->second).empty())
    return emitError(aliasDecl.getLoc())
           << "internal error: '" << name
           << "' is not an enum case without a payload";

  aliasDecl.resolvedness = DeclResolvedness::body;
  if (structDecl.isErroneous() ||
      enumExhaustiveDeclFailedConformance(structDecl, aliasDecl.getLoc())) {
    aliasDecl.setErroneous();
    return success();
  }

  ASTType selfType = structDecl.getSelfType();
  if (structDeclOp.isEnum())
    if (auto value =
            buildEnumCaseConstant(structDeclOp, selfType, enumCase->first,
                                  aliasDecl.getLoc(), shared)) {
      aliasOp.setParamDeclAttr(ParamDeclAttr::get(name, selfType.mlirType));
      aliasOp.setValueAttr(value);
      return success();
    }

  // Evaluate Self.__enum_init[case]() at compile time.
  IREmitter emitter(structDecl, EC_AliasValue);
  SyntheticNode node(aliasDecl.getLoc());
  CallOperands operands(CallSyntax::kMethodCallSynthetic, &node,
                        ExprDest(EC_AliasValue));
  CValue value = emitEnumInitCall(emitter, structDecl, selfType,
                                  enumCase->first, std::move(operands), &node);
  if (!value || !value.getIfPValue()) {
    aliasDecl.setErroneous();
    return success();
  }
  aliasOp.setParamDeclAttr(ParamDeclAttr::get(name, selfType.mlirType));
  aliasOp.setValueAttr(value.getIfPValue().get());
  return success();
}
