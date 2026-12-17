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
// This file implements the IR Value classes.
//
//===----------------------------------------------------------------------===//

#include "Mojo/MojoParser/IRValues.h"
#include "ExprNodes.h"
#include "IREmitter.h"
#include "OverloadSet.h"
#include "Signatures.h"

#include "Mojo/Interpreter/InterpreterAttrs.h"
#include "Mojo/KGENDialect/KGENParameters.h"
#include "Mojo/KGENDialect/KGENTypes.h"
#include "Mojo/LITDialect/LITOps.h"
#include "Mojo/LITDialect/LITUtils.h"
#include "Mojo/MojoParser/DeclResolver.h"
#include "Mojo/MojoParser/ExprNode.h"
#include "Mojo/POPDialect/POPTypes.h"

#include "llvm/Support/SMLoc.h"

using namespace M;
using namespace M::KGEN;
using namespace M::KGEN::LIT;

//===----------------------------------------------------------------------===//
// IRValue Implementation Logic.
//===----------------------------------------------------------------------===//

static raw_ostream &printStorage(raw_ostream &os,
                                 const AnyValue::Storage &storage,
                                 bool isDump = false) {
  if (isa<NullRepresentation>(storage)) {
    os << "<NULL IR Value>\n";
  } else if (auto val = dyn_cast<PValue>(storage)) {
    if (isDump)
      os << "P: ";
    os << val.get();
  } else if (auto val = dyn_cast<SRValue>(storage)) {
    if (isDump)
      os << "SR: ";
    os << val;
  } else if (auto val = dyn_cast<MRValue>(storage)) {
    if (isDump)
      os << "MR: ";
    os << val;
  } else if (auto val = dyn_cast<SBValue>(storage)) {
    if (isDump)
      os << "SB: ";
    os << val;
  } else if (auto val = dyn_cast<MBValue>(storage)) {
    if (isDump)
      os << "MB: ";
    os << val;
  } else if (auto val = dyn_cast<MBPValue>(storage)) {
    if (isDump)
      os << "MBP: ";
    os << val;
  } else if (auto val = dyn_cast<OverloadSetUValue>(storage)) {
    if (isDump)
      os << "OverloadSetUValue: ";
    os << '"' << val->baseName << "\" " << val->fnDecls.size()
       << " candidates.\n";
    val->dump();
  } else if (isa<InitializerUValue>(storage)) {
    if (isDump)
      os << "InitializerUValue";
    switch (cast<InitializerUValue>(storage).syntax) {
    case InitializerUValue::kSliceLiteral:
      os << "[SliceLiteral]:";
      break;
    case InitializerUValue::kListLiteral:
      os << "[ListLiteral]:";
      break;
    case InitializerUValue::kDictLiteral:
      os << "[DictLiteral]:";
      break;
    case InitializerUValue::kSetInitLiteral:
      os << "[SetInitLiteral]:";
      break;
    }
    os << cast<InitializerUValue>(storage).get();
  } else if (auto val = dyn_cast<InferredBaseAttrRefUValue>(storage)) {
    if (isDump)
      os << "InferredBaseAttrRefUValue: ";
    if (!val)
      os << "<<NULL>>";
    else {
      // Print the inferred attribute expression (e.g. `.f64`).
      val.getExpr()->print(os);
    }
  } else if (auto val = dyn_cast<LambdaUValue>(storage)) {
    if (isDump)
      os << "LambdaUValue: ";
    if (!val)
      os << "<<NULL>>";
    else
      os << "lambda " << val.getPartialSignature();
  } else if (auto val = dyn_cast<MLValue>(storage)) {
    if (isDump)
      os << "ML: ";
    os << val;
  } else if (auto val = dyn_cast<RLValue>(storage)) {
    if (isDump)
      os << "RL: ";
    os << val;
  } else if (auto val = dyn_cast<PMBValue>(storage)) {
    if (isDump)
      os << "PMB: ";
    os << val.get();
  } else if (auto val = dyn_cast<PMRValue>(storage)) {
    if (isDump)
      os << "PMR: ";
    os << val.get();
  } else if (auto dlv = dyn_cast<DLValue>(storage)) {
    if (isDump)
      os << "DLV ";
    if (!dlv)
      os << "<<NULL>>";
    else
      dlv->print(os);
  } else {
    os << "<UNKNOWN IRVALUE>";
  }
  return os;
}

raw_ostream &LIT::operator<<(raw_ostream &os, PValue value) {
  return printStorage(os, value);
}
raw_ostream &LIT::operator<<(raw_ostream &os, OverloadSetUValue value) {
  return printStorage(os, value);
}
raw_ostream &LIT::operator<<(raw_ostream &os, LambdaUValue value) {
  return printStorage(os, value);
}
raw_ostream &LIT::operator<<(raw_ostream &os, InitializerUValue value) {
  return printStorage(os, value);
}
raw_ostream &LIT::operator<<(raw_ostream &os, InferredBaseAttrRefUValue value) {
  return printStorage(os, value);
}
raw_ostream &LIT::operator<<(raw_ostream &os, UValue value) {
  return printStorage(os, value.getStorage());
}
raw_ostream &LIT::operator<<(raw_ostream &os, RValue value) {
  return printStorage(os, value.getStorage());
}
raw_ostream &LIT::operator<<(raw_ostream &os, CValue value) {
  return printStorage(os, value.getStorage());
}
raw_ostream &operator<<(raw_ostream &os, LValue value) {
  return printStorage(os, value.getStorage());
}
raw_ostream &operator<<(raw_ostream &os, BValue value) {
  return printStorage(os, value.getStorage());
}
raw_ostream &LIT::operator<<(raw_ostream &os, AnyValue value) {
  return printStorage(os, value.getStorage());
}

void PValue::dump() const { printStorage(llvm::errs(), *this, true) << '\n'; }
void PMBValue::dump() const { printStorage(llvm::errs(), *this, true) << '\n'; }
void PMRValue::dump() const { printStorage(llvm::errs(), *this, true) << '\n'; }

void CValue::dump() const {
  printStorage(llvm::errs(), getStorage(), true) << '\n';
}
void UValue::dump() const {
  printStorage(llvm::errs(), getStorage(), true) << '\n';
}
void RValue::dump() const {
  printStorage(llvm::errs(), getStorage(), true) << '\n';
}
void LValue::dump() const {
  printStorage(llvm::errs(), getStorage(), true) << '\n';
}
void BValue::dump() const {
  printStorage(llvm::errs(), getStorage(), true) << '\n';
}
void AnyValue::dump() const {
  printStorage(llvm::errs(), getStorage(), true) << '\n';
}

ASTType AnyValue::getRValueTypeIfResolvable() const {
  if (auto cValue = getIfCValue())
    return cValue.getRValueType();
  // Otherwise, try to narrow an overload set to a PValue.
  if (auto ovSet = getIfOverloadSet())
    if (auto pValue = ovSet->getIfPValue())
      return pValue.getRValueType();
  // Initializer lists have no implied type.
  return ASTType();
}

static ASTType getTypeFrom(AnyValue::Storage storage) {
  if (isa<NullRepresentation>(storage))
    return {};
  if (auto attr = dyn_cast<PValue>(storage))
    return attr.get().getType();
  if (auto value = dyn_cast<SRValue>(storage))
    return value.getType();
  if (auto value = dyn_cast<MRValue>(storage))
    return value.getType();
  if (auto value = dyn_cast<SBValue>(storage))
    return value.getType();
  if (auto value = dyn_cast<MBValue>(storage))
    return value.getType();
  if (auto value = dyn_cast<MBPValue>(storage))
    return value.getType();
  if (auto value = dyn_cast<MLValue>(storage))
    return value.getType();
  if (auto value = dyn_cast<RLValue>(storage))
    return value.getType();
  if (auto value = dyn_cast<PMBValue>(storage))
    return value.getType();
  if (auto value = dyn_cast<PMRValue>(storage))
    return value.getType();
  if (auto value = dyn_cast<DLValue>(storage))
    return value->elementType;
  assert(!isa<OverloadSetUValue>(storage) && "overloaded rvalue has no type");
  assert(!isa<InferredBaseAttrRefUValue>(storage) &&
         "inferred base attr ref has no type");
  assert(!isa<LambdaUValue>(storage) && "unresolved lambda has no type");
  llvm_unreachable("unknown IRValue");
}

ASTType RValue::getType() const { return getTypeFrom(storage); }
ASTType CValue::getType() const { return getTypeFrom(storage); }
ASTType BValue::getType() const { return getTypeFrom(storage); }
ASTType LValue::getType() const { return getTypeFrom(storage); }

PValue::PValue(Type value)
    : storage(value
                  ? TypeParamAttr::get(value, ASTType(value).extractMetaType())
                  : Attribute()) {}

/// If this value /is/ a type return it.
ASTType PValue::getIfTypeValue() const {
  TypedAttr attr = get();
  // If this is a parameter expression of type value, use ParamType to turn
  // it into a type.
  if (LIT::isTypeExpr(attr))
    return ParamType::get(attr);
  return {};
}

/// Given an RValue, return a PMBValue that wraps it.
PMBValue PMBValue::getFromPValue(PValue value) {
  auto origin = ComptimeOriginAttr::get(value.get().getContext(), false);
  return {StoreToMemAttr::get(value, RefType::get(value.getType(), origin))};
}

/// Return the RValue that this wraps.
TypedAttr PMBValue::getUnderlyingRValue() const {
  return cast<StoreToMemAttr>(storage).getValue();
}

/// Given an RValue, return a PMRValue that wraps it.
PMRValue PMRValue::getFromPValue(PValue value) {
  auto origin = ComptimeOriginAttr::get(value.get().getContext(), true);
  return {StoreToMemAttr::get(value, RefType::get(value.getType(), origin))};
}

/// Return the RValue that this wraps.
TypedAttr PMRValue::getUnderlyingRValue() const {
  return cast<StoreToMemAttr>(storage).getValue();
}

/// If this value is a type, then return it.  This can happen when this is a
/// PValue with a type metatype (e.g. a computed type) or if it is some other
/// value that has struct metatype type.
ASTType VariantValueStorageBase::getIfTypeValue() const {
  // We can only evaluate this on CValues.
  auto cv = CValue::getFrom(storage);
  if (!cv)
    return {};

  // If this is a PValue, then we can use it directly.
  if (auto value = dyn_cast<PValue>(storage))
    return value.getIfTypeValue();

  // Otherwise, check to see if this is some other sort of value that is
  // returning a struct metatype.  If so, we know it is a singleton result.
  if (auto structMeta = sugarDynCast<StructMetaType>(cv.getRValueType()))
    return structMeta.getType();

  return {};
}

/// This method looks through references to return the element type.
ASTType RValue::getRValueType() const {
  auto type = getType();
  if (isa<MRValue, PMRValue>(storage))
    return type.getReferenceElementType();
  return type;
}

ASTType CValue::getRValueType() const {
  auto type = getType();
  if (isMValue())
    return type.getReferenceElementType();
  if (auto rl = dyn_cast<RLValue>(storage))
    return rl.getRValueType();
  return type;
}

ASTType LValue::getRValueType() const {
  auto type = getType();
  if (auto ml = dyn_cast<MLValue>(storage))
    return ml.getRValueType();
  if (auto rl = dyn_cast<RLValue>(storage))
    return rl.getRValueType();
  return type;
}

ASTType BValue::getRValueType() const {
  auto type = getType();
  if (isMValue())
    return type.getReferenceElementType();
  return type;
}

/// Given an MValue, return the underlying reference.
Value VariantValueStorageBase::getMValueReference() const {
  if (auto lvalue = dyn_cast<MLValue>(storage))
    return lvalue;
  if (auto rl = dyn_cast<RLValue>(storage))
    return rl;
  if (auto rvalue = dyn_cast<MRValue>(storage))
    return rvalue;
  if (auto bvalue = dyn_cast<MBValue>(storage))
    return bvalue;
  if (auto mbpvalue = dyn_cast<MBPValue>(storage))
    return mbpvalue;
  assert(!isa<PMBValue>(storage) && !isa<PMRValue>(storage) &&
         "getMValueReference() doesn't work on PMBValue or PMRValue");
  llvm_unreachable("invalid use of non-MValue");
}

RefType VariantValueStorageBase::getMValueType() const {
  if (auto pmbvalue = dyn_cast<PMBValue>(storage))
    return pmbvalue.getRefType();
  if (auto pmrvalue = dyn_cast<PMRValue>(storage))
    return pmrvalue.getRefType();
  return sugarCast<RefType>(getMValueReference().getType());
}

/// Given an S*Value, return the underlying register.
Value VariantValueStorageBase::getSValueRegister() const {
  if (auto rvalue = dyn_cast<SRValue>(storage))
    return rvalue;
  if (auto bvalue = dyn_cast<SBValue>(storage))
    return bvalue;
  llvm_unreachable("invalid use of non-SValue");
}

/// Given an S*Value or M*Value, return the underlying register/reference.  If
/// not, return a null Value.
Value VariantValueStorageBase::getMlirValue() const {
  if (auto lvalue = dyn_cast<MLValue>(storage))
    return lvalue;
  if (auto rvalue = dyn_cast<MRValue>(storage))
    return rvalue;
  if (auto bvalue = dyn_cast<MBValue>(storage))
    return bvalue;
  if (auto mbpvalue = dyn_cast<MBPValue>(storage))
    return mbpvalue;
  if (auto rvalue = dyn_cast<SRValue>(storage))
    return rvalue;
  if (auto bvalue = dyn_cast<SBValue>(storage))
    return bvalue;
  if (auto rlvalue = dyn_cast<RLValue>(storage))
    return rlvalue;
  return Value();
}

void PMBValue::check() const {
#ifndef NDEBUG
  auto storeToMem = ::sugarDynCast<StoreToMemAttr>(get());
  assert(storeToMem && "PMBValue can only be used for a comptime memory value");
  assert(::sugarIsa<RefType>(storeToMem.getType()) &&
         "PMBValue should be a ref");
  assert(::sugarIsa<ComptimeOriginAttr>(getRefType().getOrigin()) &&
         "PMBValue should have a comptime origin");
  assert(getRefType().isMutableKnown(false) && "PMBValue should be immutable");
#endif
}

void PMRValue::check() const {
#ifndef NDEBUG
  auto storeToMem = ::sugarDynCast<StoreToMemAttr>(get());
  assert(storeToMem && "PMRValue can only be used for a comptime memory value");
  assert(::sugarIsa<RefType>(storeToMem.getType()) &&
         "PMRValue should be a ref");
  assert(::sugarIsa<ComptimeOriginAttr>(getRefType().getOrigin()) &&
         "PMRValue should have a comptime origin");
  assert(getRefType().isMutableKnown(true) && "PMRValue should be mutable");
#endif
}

void MRValue::check() const {
  assert(::sugarIsa<RefType>(Value::getType()) &&
         ::sugarCast<RefType>(Value::getType()).isMutableKnown(true) &&
         "MRValue can only be used for a mutable reference");
}

void MLValue::check() const {
  assert(::sugarIsa<RefType>(Value::getType()) &&
         ::sugarCast<RefType>(Value::getType()).isMutableKnown(true) &&
         "MLValue can only be used for a mutable reference");
}

void RLValue::check() const {
  assert(::sugarIsa<RefType>(Value::getType()) &&
         ::sugarCast<RefType>(Value::getType()).isMutableKnown(true) &&
         "RLValue can only be used for a mutable reference");
  assert(::sugarIsa<RefType>(
             ::sugarCast<RefType>(Value::getType()).getElementType()) &&
         "RLValue should be ref of ref");
}

void MBValue::check() const {
  // MBValue allow any mutability.
  assert(::sugarIsa<RefType>(Value::getType()));
}

void MBPValue::check() const {
  assert(::sugarIsa<RefType>(Value::getType()) &&
         ::sugarCast<RefType>(Value::getType()).getMutabilityClass() ==
             OriginType::Parametric &&
         "MBPValue can only be used for a parametric mutability reference");
}

/// Given a value of !lit.ref type, return an MLValue/MBValue/MBPValue
/// depending on the mutability of the reference.
CValue CValue::getMValueForRef(Value refValue) {
  switch (sugarCast<RefType>(refValue.getType()).getMutabilityClass()) {
  case OriginType::Mutable:
    return MLValue(refValue);
  case OriginType::Immutable:
    return MBValue(refValue);
  case OriginType::Parametric:
    return MBPValue(refValue);
  }
}

//===----------------------------------------------------------------------===//
// OverloadSetUValue
//===----------------------------------------------------------------------===//

OverloadSetUValue::OverloadSetUValue() = default;
OverloadSetUValue::OverloadSetUValue(const OverloadSetUValue &existing)
    : storage(existing.storage.copy()) {}
OverloadSetUValue::OverloadSetUValue(RCRef<OverloadSetWrapper> storage)
    : storage(std::move(storage)) {}
OverloadSetUValue::~OverloadSetUValue() = default;

OverloadSetUValue &
OverloadSetUValue::operator=(const OverloadSetUValue &existing) {
  storage = existing.storage.copy();
  return *this;
}

OverloadSetUValue OverloadSetUValue::create(OverloadSet &&set) {
  return OverloadSetUValue(takeRCRef(new OverloadSetWrapper{std::move(set)}));
}

//===----------------------------------------------------------------------===//
// LambdaUValue
//===----------------------------------------------------------------------===//

/// Reference-counted storage that keeps LambdaUValue copyable.
struct LambdaUValue::LambdaWrapper
    : public NonAtomicallyReferenceCounted<LambdaWrapper> {
  SMLoc loc;

  ArrayRef<ParsedArgument> args;
  ArrayRef<ParsedArgument> params;
  const ParsedArgument *resultArg = nullptr;

  const ExprNode *bodyExpr = nullptr;

  ArrayRef<Capture> captures;
  bool hasExplicitCaptureList = false; // whether a `{...}` was written at all
  std::optional<CaptureConvention> captureAllByConvention;

  FnTypeGeneratorType partialSig;
  FnTypeGeneratorType tentativeSig;
};

LambdaUValue::LambdaUValue() = default;
LambdaUValue::LambdaUValue(const LambdaUValue &existing)
    : storage(existing.storage.copy()) {}
LambdaUValue::LambdaUValue(RCRef<LambdaWrapper> storage)
    : storage(std::move(storage)) {}
LambdaUValue::~LambdaUValue() = default;

LambdaUValue &LambdaUValue::operator=(const LambdaUValue &existing) {
  storage = existing.storage.copy();
  return *this;
}

/// Type checks the body of a lambda whose parameters and arguments are all
/// typed, to find its elided result type and, when no effects are written, the
/// error type that it raises. The body is checked in the scope of
/// `tcSignature`, and the types refer to its parameters and implicit origins by
/// index, as `partialSig` does. Returns std::nullopt after reporting an error.
static std::optional<std::pair<ASTType, ASTType>>
inferBodyTypes(IREmitter &emitter, FnTypeGeneratorType partialSig,
               const TypeCheckedFnSignature &tcSignature,
               const ExprNode *bodyExpr) {
  SharedState &shared = emitter.shared;
  bool inferRaises = partialSig.getFnEffects().isUnresolved();
  SMLoc bodyLoc = bodyExpr->getLoc();
  std::optional<std::pair<ASTType, ASTType>> bodyTypes;
  IREmitter(tcSignature.paramList.declScope, EC_TypeOf)
      .emitExpressionWithoutEvaluatingIt(
          bodyExpr, EC_TypeOf,
          [&](CValue result, IREmitter &bodyEmitter, Block &bodyBlock) {
            // Loading a DLValue calls its getter, which can raise.
            DLValue dlValue = result.getIfDLValue();
            if (inferRaises && dlValue) {
              ExprDest loadDest(EC_TypeOf);
              result = dlValue->emitLoad(loadDest, bodyEmitter);
              if (!result)
                return;
            }

            ASTType errorType;
            RaiseContext &raises = *bodyEmitter.getRaiseContext();
            if (inferRaises && raises.getNumErrorSlots() != 0) {
              errorType = raises.findUnifiedErrorType(bodyEmitter);
              if (!errorType) {
                auto diag = bodyEmitter.emitError(bodyLoc);
                diag << "error types raised in the lambda body must have a "
                        "common type: ";
                llvm::interleaveComma(raises.getPendingErrorTypes(), diag);
                return;
              }
            }

            ASTType resultType = result.getRValueType();
            if (auto nm = resultType.getNonmaterializableTarget(shared))
              resultType = nm;

            // The signature cannot name an origin that the body declares.
            auto capturesBodyOrigin = [&](ASTType type, StringRef kind) {
              VarDeclOp decl =
                  bodyEmitter.findOriginDeclaredIn(type, bodyBlock);
              if (!decl)
                return false;
              auto diag = bodyEmitter.emitError(bodyLoc);
              diag << "inferred " << kind << " type " << type
                   << " must not capture the origin of a value created in "
                      "the lambda body";
              diag.attachNote(decl.getLoc()) << "value created here";
              return true;
            };
            if (capturesBodyOrigin(resultType, "return") ||
                (errorType && capturesBodyOrigin(errorType, "error")))
              return;

            bodyTypes = {resultType, errorType};
          });

  if (!bodyTypes)
    return std::nullopt;

  // The body names the parameters and implicit origins that the scope of
  // `tcSignature` declares, but the signature refers to them by index.
  IndexRefRemapper paramRemapper(tcSignature.paramList.paramDeclAttrs);
  return std::make_pair(paramRemapper.replace(bodyTypes->first.mlirType),
                        paramRemapper.replace(bodyTypes->second.mlirType));
}

/// Builds the signature that a lambda takes without a contextual type, by
/// filling each unresolved entry of `partialSig` with its default and with the
/// given result type. A lambda with no written effects raises `bodyErrorType`,
/// or does not raise when that is null. Returns null if `resultType` is
/// unresolved.
///
/// NOTE: This function assumes that all parameter and argument types are fully
/// specified in the lambda expression.
static FnTypeGeneratorType tryBuildTentativeSig(IREmitter &emitter, SMLoc loc,
                                                FnTypeGeneratorType partialSig,
                                                Type resultType,
                                                ASTType bodyErrorType) {
  if (isa<UnresolvedType>(resultType))
    return nullptr;

  SharedState &shared = emitter.shared;
  MLIRContext *ctx = shared.getContext();

  FuncType partialBody = partialSig.getBody();
  ArrayRef<Type> argTypes = partialBody.getArguments();
  ArrayRef<ArgConvention> argConventions = partialBody.getArgConventions();
  PogListAttr argListAttrs = partialBody.getArgListAttrs();
  ArrayRef<PogMetadataAttr> argPogs = argListAttrs.getPogs();
  auto metadata = cast<FnOriginMetadataAttr>(partialBody.getMetadata());

  FnEffects partialEffects = partialBody.getFnEffects();
  bool mightThrow = partialEffects.isThrows() || partialEffects.isUnresolved();
  bool hasResultSlot = partialBody.hasMemoryOnlyResult();
  size_t numUserArgs = argTypes.size() - mightThrow - hasResultSlot;

  // If error/result type are specified, adjust the number of implicit origin
  // created for them: they will be added later when resolving the types.
  // A signature with explicit effects, such as `abi("C")`, may have neither
  // slot.
  size_t numImplicitOrigins = metadata.getNumImplicitOriginDecls();
  if (mightThrow && !isa<UnresolvedType>(partialBody.getUserThrownType()))
    --numImplicitOrigins;
  if (hasResultSlot && !isa<UnresolvedType>(partialBody.getUserResultType()))
    --numImplicitOrigins;

  // Finalize the arg types of the function types first.
  SmallVector<Type> newArgTypes(argTypes.take_front(numUserArgs));
  SmallVector<PogMetadataAttr> newPogs(argPogs.take_front(numUserArgs));
  SmallVector<ArgConvention> newConventions(
      argConventions.take_front(numUserArgs));
  // A typed argument without a convention already defaults to `imm` during
  // parsing.
  assert(llvm::none_of(newConventions,
                       [](ArgConvention convention) {
                         return convention == ArgConvention::Unresolved;
                       }) &&
         "typed lambda argument has an unresolved convention");

  // A util to add result/error slot to the fn sig.
  auto addSlot = [&](ASTType type, ArgConvention convention,
                     PogMetadataAttr pog) {
    auto origin =
        ImplicitOriginRefAttr::get(ctx, /*depth=*/0, numImplicitOrigins++,
                                   OriginType::get(ctx, /*isMutable=*/true));
    newArgTypes.push_back(RefType::get(type, origin));
    newConventions.push_back(convention);
    newPogs.push_back(pog);
  };

  // A lambda with no written effects raises `bodyErrorType` when there is one.
  FnEffects effects = partialEffects;
  ASTType thrownType = partialBody.getUserThrownType();
  if (partialEffects.isUnresolved()) {
    effects = FnEffects().setThrows(bool(bodyErrorType));
    thrownType = bodyErrorType;
  }

  if (effects.isThrows()) {
    // If the effect is set to be thrown, but the type is unspecified, default
    // the error type to `std.Error`.
    if (!thrownType || isa<UnresolvedType>(thrownType))
      thrownType =
          shared.lookupBuiltinType("Error", emitter.getDeclScope(), loc);
    // TODO: make this an error.
    assert(thrownType && "failed to resolve std.Error type?");
    addSlot(thrownType, ArgConvention::ByRefError, argPogs[numUserArgs]);
  }

  Type abiResultType = resultType;
  if (effects.isThrows() || effects.isAsync() ||
      !ASTType(resultType).isRegisterPassable(loc, shared)) {
    assert(hasResultSlot && "a partial signature always has a result slot");
    addSlot(resultType, ArgConvention::ByRefResult, argPogs.back());
    if (effects.isThrows())
      abiResultType = SIMDType::getScalarBoolType(ctx);
    else
      abiResultType = shared.getNoneType();
  }

  auto newMetadata = FnOriginMetadataAttr::get(
      ctx, numImplicitOrigins, metadata.getCaptureOrigins(),
      metadata.getDefinesInteriorOrigins(), metadata.getNestedOriginAccess(),
      metadata.getAccessSets());
  auto newBody = FuncType::get(
      FunctionType::get(ctx, newArgTypes, {abiResultType}), newConventions,
      effects, newMetadata, argListAttrs.cloneWith(newPogs));
  FnTypeGeneratorType signature = partialSig.getWithBody(newBody);
  return signature;
}

LambdaUValue LambdaUValue::create(
    IREmitter &emitter, SMLoc loc, const TypeCheckedFnSignature &tcSignature,
    ArrayRef<ParsedArgument> params, ArrayRef<ParsedArgument> args,
    const ParsedArgument *resultArg, const ExprNode *bodyExpr,
    ArrayRef<Capture> captures, bool hasExplicitCaptureList,
    std::optional<CaptureConvention> captureAllByConvention) {
  FnTypeGeneratorType partialSignature = tcSignature.getFnTypeGeneratorType();
  if (!partialSignature)
    return {};
  for (const ParsedArgument &arg : tcSignature.argList.parsedArgs)
    if (arg.isErroneous)
      return {};
  partialSignature = partialSignature.replaceImplicitOriginsWithIndexes(
      tcSignature.implicitOriginDecls);

  auto *wrapper = new LambdaWrapper();
  wrapper->loc = loc;
  wrapper->args = args;
  wrapper->params = params;
  assert(resultArg);
  wrapper->resultArg = resultArg;
  wrapper->bodyExpr = bodyExpr;
  wrapper->captures = captures;
  wrapper->hasExplicitCaptureList = hasExplicitCaptureList;
  wrapper->captureAllByConvention = captureAllByConvention;
  wrapper->partialSig = partialSignature;
  LambdaUValue lambda(takeRCRef(wrapper));
  if (!lambda.hasFullyTypedArgParamList())
    return lambda;

  // A written result type completes the signature.
  Type resultType = partialSignature.getUserResultType();
  Type thrownType;
  if (isa<UnresolvedType>(resultType)) {
    std::optional<std::pair<ASTType, ASTType>> bodyTypes =
        inferBodyTypes(emitter, partialSignature, tcSignature, bodyExpr);
    if (!bodyTypes)
      return {};
    resultType = bodyTypes->first;
    thrownType = bodyTypes->second;
  }
  wrapper->tentativeSig = tryBuildTentativeSig(emitter, loc, partialSignature,
                                               resultType, thrownType);
  assert(wrapper->tentativeSig &&
         "a resolved result type gives a tentative signature");
  return lambda;
}

SMLoc LambdaUValue::getLoc() const { return storage->loc; }
FnTypeGeneratorType LambdaUValue::getPartialSignature() const {
  return storage->partialSig;
}
FnTypeGeneratorType LambdaUValue::getTentativeSignature() const {
  return storage->tentativeSig;
}
ArrayRef<ParsedArgument> LambdaUValue::getParams() const {
  return storage->params;
}
ArrayRef<ParsedArgument> LambdaUValue::getArgs() const { return storage->args; }
const ParsedArgument &LambdaUValue::getResultArg() const {
  return *storage->resultArg;
}
const ExprNode *LambdaUValue::getBodyExpr() const { return storage->bodyExpr; }
ArrayRef<LambdaUValue::Capture> LambdaUValue::getCaptures() const {
  return storage->captures;
}
bool LambdaUValue::hasExplicitCaptureList() const {
  return storage->hasExplicitCaptureList;
}
std::optional<CaptureConvention>
LambdaUValue::getCaptureAllByConvention() const {
  return storage->captureAllByConvention;
}

//===----------------------------------------------------------------------===//
// InitializerUValue
//===----------------------------------------------------------------------===//

/// This provides a wrapper around CallOperands which is reference counted,
/// allowing InitializerUValue to maintain it while still being copyable.
struct InitializerUValue::ImplWrapper
    : public NonAtomicallyReferenceCounted<ImplWrapper> {
  ImplWrapper(CallOperands &&operands) : operands(std::move(operands)) {}
  CallOperands operands;
};

InitializerUValue::InitializerUValue(const InitializerUValue &existing)
    : syntax(existing.syntax), storage(existing.storage.copy()) {}
InitializerUValue::InitializerUValue(Syntax syntax, RCRef<ImplWrapper> storage)
    : syntax(syntax), storage(std::move(storage)) {}
InitializerUValue::~InitializerUValue() = default;

InitializerUValue &
InitializerUValue::operator=(const InitializerUValue &existing) {
  storage = existing.storage.copy();
  return *this;
}

InitializerUValue InitializerUValue::create(Syntax syntax,
                                            CallOperands &&operands) {
  return InitializerUValue(syntax,
                           takeRCRef(new ImplWrapper{std::move(operands)}));
}

const CallOperands &InitializerUValue::get() const { return storage->operands; }

void LIT::addNoneLiteralMarker(CallOperands &operands, StringRef kwargName,
                               IREmitter &emitter) {
  // Emit the None in a parameter context so we don't eagerly generated IR into
  // the body of any current function.
  auto paramEmitter = emitter.getParamEmitter(EC_CollectionLiteral);
  SimpleLiteralNode noneLiteral(SimpleLiteralNode::kNoneLiteral,
                                operands.callExpr->getLoc());
  RValue noneValue =
      paramEmitter.emitExprRValue(&noneLiteral, EC_CollectionLiteral);
  assert(noneValue && "failed to emit None literal");
  operands.add(StringAttr::get(paramEmitter.getContext(), kwargName),
               {noneValue, operands.callExpr}, ArgUnpackStyle::kKeyword);
}

ASTType InitializerUValue::getDefaultType(SharedState &shared) const {
  auto loc = get().callExpr->getLoc();
  switch (syntax) {
  case Syntax::kListLiteral:
    return shared.getStandardCollectionType(loc, "Array");
  case Syntax::kDictLiteral:
    return shared.getStandardCollectionType(loc, "Dict");
  case Syntax::kSetInitLiteral:
    return shared.getStandardCollectionType(loc, "Set");
  case Syntax::kSliceLiteral:
    // Use the more restrictive contiguous slice if we know statically that the
    // stride is `None`.
    PValue stride = get()[2].ir.getIfPValue();
    if (stride && isa<KGEN::NoneType>(stride.getType()))
      return shared.getBuiltinSliceType(loc, "ContiguousSlice");
    return shared.getBuiltinSliceType(loc, "Slice");
  }
}

/// Given an inferred type for this initializer list, return the operands that
/// we should use to try to construct it.  This returns failure if invalid.
CallOperands
InitializerUValue::getOperandsForInferredType(ASTType type, ExprDest &&dest,
                                              IREmitter &emitter) const {
  CallOperands operands(get(), std::move(dest));
  switch (syntax) {
  case Syntax::kSliceLiteral:
    addNoneLiteralMarker(operands, "__slice_literal__", emitter);
    break;
  case Syntax::kListLiteral:
    addNoneLiteralMarker(operands, "__list_literal__", emitter);
    break;
  case Syntax::kDictLiteral:
    addNoneLiteralMarker(operands, "__dict_literal__", emitter);
    break;
  case Syntax::kSetInitLiteral:
    // Given we have an inferred type, we can interrogate it a bit.  If there
    // are any keyword arguments, then we leave this as an initializer list.
    if (llvm::any_of(operands.values, [](const auto &operand) {
          return operand.keyword != StringAttr();
        }))
      break;

    // Otherwise if this is an empty initializer list, check to see if the type
    // conforms to the dict protocol.  If so, we emit this as a dict literal so
    // {} turns into a dict with PythonObject.

    // Convert MySet[*(0, 0)] to MySet[?] so we can infer the parameter(s).
    type = type.extractAndRelinkParamRef(emitter.shared);
    if (operands.values.empty()) {
      auto getEmptyList = [&]() -> AnyValue {
        return InitializerUValue::create(InitializerUValue::kListLiteral,
                                         CallOperands(CallSyntax::kTypeCall,
                                                      operands.callExpr,
                                                      EC_CollectionLiteral));
      };

      // Call __init__(keys=[], values=[], __dict_literal__=())
      CallOperands dictOperands(CallSyntax::kTypeCall, operands.callExpr,
                                std::move(operands.dest));
      dictOperands.add({getEmptyList(), operands.callExpr});
      dictOperands.add({getEmptyList(), operands.callExpr});
      addNoneLiteralMarker(dictOperands, "__dict_literal__", emitter);
      FailureOr<CalleeResult> pValue =
          OverloadSet::canConstructType(type, dictOperands, emitter.declScope);
      if (succeeded(pValue) && pValue->isYes())
        return dictOperands;
      operands.dest = std::move(dictOperands.dest);
    }

    // Otherwise, check to see if we can emit this as a set literal. It will
    // take precedent over initializer list emission, because (e.g.)
    // PythonObject's set literal ctor takes a required keyword argument.
    CallOperands setOperands(operands, std::move(operands.dest));
    addNoneLiteralMarker(setOperands, "__set_literal__", emitter);
    FailureOr<CalleeResult> pValue =
        OverloadSet::canConstructType(type, setOperands, emitter.declScope);
    if (succeeded(pValue) && pValue->isYes())
      return setOperands;

    // Otherwise, leave it alone as an initializer list.
    operands.dest = std::move(setOperands.dest);
    break;
  }
  return operands;
}

/// Emit this as a CValue if it can be resolved, otherwise emit an ambiguity
/// error and return null.
CValue InitializerUValue::emitAsCValue(IREmitter &emitter, ExprDest &dest) {

  // If we have the inferred contextual type, we can emit the constructor call.
  if (ASTType expectedType = dest.getExpectedTypeIfSpecified()) {
    CallOperands operands =
        getOperandsForInferredType(expectedType, std::move(dest), emitter);
    return emitter.emitConstructorCall(expectedType, std::move(operands));
  }

  // Keep the destination with the caller for error recovery until the literal
  // can be emitted as a constructor call.
  auto unifyOperands =
      [&](ArrayRef<OperandValue> operands) -> FailureOr<CallOperands> {
    assert(!operands.empty() && "empty operands cannot be unified");

    // Emit all the values as CValues without a contextual type.
    SmallVector<CValue> elements;
    for (const auto &operand : operands) {
      auto value = emitter.emitCValue(operand, EC_CollectionLiteral);
      if (!value)
        return failure();
      elements.push_back(value);
    }

    // Okay, now we can pairwise merge the elements into the first element to
    // get a final unified element type (as the first element's type).
    const ExprNode *lhsExpr = get()[0].expr;
    for (size_t i = 1; i != elements.size(); ++i) {
      if (failed(emitter.coerceTypesToEachOther(lhsExpr->getLoc(), elements[0],
                                                lhsExpr, elements[i],
                                                get()[i].expr, {})))
        return failure();
    }

    // If that succeeded, then the final result type of the first element is
    // the unified element type, which could have changed across each of the
    // elements. Form the constructor's operand list with a consistent element
    // type which will be used for the constructor call, allowing it to infer
    // the element type.
    CallOperands result(CallSyntax::kTypeCall, get().callExpr,
                        dest.getContext());
    for (auto [i, elt] : llvm::enumerate(elements)) {
      auto *expr = get()[i].expr;

      // Make sure all of the elements agree with the first element's unified.
      if (failed(emitter.coerceTypesToEachOther(lhsExpr->getLoc(), elements[0],
                                                lhsExpr, elements[i],
                                                get()[i].expr, {})))
        return failure();
      result.add({elt, expr});
    }
    return result;
  };

  // Otherwise, handle defaulting.
  switch (syntax) {
  case Syntax::kSliceLiteral: {
    ASTType defaultType = getDefaultType(emitter.shared);
    if (!defaultType)
      return {};
    CallOperands operands =
        getOperandsForInferredType(defaultType, std::move(dest), emitter);
    return emitter.emitConstructorCall(defaultType, std::move(operands));
  }
  case Syntax::kListLiteral: {
    if (get().empty()) {
      emitter.emitError(get().callExpr->getLoc(),
                        "cannot emit an empty list without a contextual type");
      return {};
    }

    auto operands = unifyOperands(get().values);
    if (failed(operands))
      return {};

    // Add the __list_literal__ kwarg.
    addNoneLiteralMarker(*operands, "__list_literal__", emitter);
    auto arrayType = emitter.shared.getStandardCollectionType(
        get().callExpr->getLoc(), "Array");
    if (!arrayType)
      return {};
    operands->dest = std::move(dest);
    return emitter.emitConstructorCall(arrayType, std::move(*operands));
  }
  case Syntax::kDictLiteral: {
    // Let the nested list literals try to infer their own common element
    // types recursively.  We just default to Dict.
    auto dictType = emitter.shared.getStandardCollectionType(
        get().callExpr->getLoc(), "Dict");
    if (!dictType)
      return {};
    CallOperands operands(get(), std::move(dest));
    addNoneLiteralMarker(operands, "__dict_literal__", emitter);
    return emitter.emitConstructorCall(dictType, std::move(operands));
  }
  case Syntax::kSetInitLiteral: {
    // If there are values with no keywords, then this can be emitted as a
    // set, inferring the element type from the values.  If there are
    // keywords, or if it is empty, then this is an error.
    bool hasKWArg = llvm::any_of(get().values, [](const auto &operand) {
      return operand.keyword != StringAttr();
    });
    if (hasKWArg || get().values.empty()) {
      auto diag = emitter.emitError(get().callExpr->getLoc());
      if (dest.getContext() == EC_DefaultArgument) {
        diag << "cannot infer initializer list type for default value from "
                "parametric type; use an explicit constructor call";
      } else {
        diag << "cannot emit initializer list without a contextual type";
      }
      return {};
    }

    // Otherwise, all values, just pass them into Set constructor.
    auto operands = unifyOperands(get().values);
    if (failed(operands))
      return {};

    // Add the __set_literal__ kwarg.
    addNoneLiteralMarker(*operands, "__set_literal__", emitter);

    auto setType = emitter.shared.getStandardCollectionType(
        get().callExpr->getLoc(), "Set");
    if (!setType)
      return {};
    operands->dest = std::move(dest);
    return emitter.emitConstructorCall(setType, std::move(*operands));
  }
  }
  return {};
}

CValue LambdaUValue::emitAsCValue(IREmitter &emitter, ExprDest &dest) {
  FnTypeGeneratorType ctxSig = nullptr;
  bool requireThin = false;
  if (auto expectType = dest.getExpectedTypeIfSpecified();
      expectType && sugarIsa<FnTypeGeneratorType>(expectType)) {
    // If the ctxSig is a fn pointer, just use it as the ctx signature, in that
    // case, we must be emitting a thin lambda (since user can never spell out a
    // anonymous closure type).
    ctxSig = sugarCast<FnTypeGeneratorType>(expectType);
    requireThin = true;
  }
  auto cVal = emitter.getDeclResolver()
                  .resolveAnonymousClosure(*this, ctxSig, requireThin, emitter)
                  .getIfCValue();
  return emitter.emitResult(cVal, getBodyExpr(), dest).getIfCValue();
}

CValue LambdaUValue::emitAsCValue(IREmitter &emitter,
                                  FnTypeGeneratorType ctxSig,
                                  bool requireThin) {
  return emitter.getDeclResolver()
      .resolveAnonymousClosure(*this, ctxSig, requireThin, emitter)
      .getIfCValue();
}

bool LambdaUValue::hasFullyTypedArgParamList() const {
  auto typed = [](const ParsedArgument &a) -> bool { return a.typeExpr; };
  return llvm::all_of(getParams(), typed) && llvm::all_of(getArgs(), typed);
}

//===----------------------------------------------------------------------===//
// InferredBaseAttrRefUValue
//===----------------------------------------------------------------------===//

/// Rewrite an inferred-base attribute expression (e.g. `.float64` or
/// `.hsb_to_rgb(...)`) into a concrete expression whose attribute base is a
/// `SyntheticNode` holding `expectedType` (e.g. `Color.hsb_to_rgb(...)`).
static const ExprNode *resolveInferredBaseAttrRef(const ExprNode *expr,
                                                  ASTType expectedType,
                                                  SharedState &shared) {

  // Note: the type checker has a fixed grammar of nodes that can be converted
  // into an InferredBaseAttrRefUValue.  This does not (and should not) cover
  // all theoretical nodes, basically just those that form attribute references
  // and static method calls.
  switch (expr->kind) {
  case ExprNode::kInferredAttributeRef: {
    auto &inferred = *cast<InferredAttributeRefNode>(expr);
    // Materialize the contextual type as a synthetic base expression so
    // attribute lookup can resolve against it.
    auto *base = shared.stmtAllocator.create<SyntheticNode>(
        inferred.getLoc(), AnyValue(PValue(expectedType)));
    return shared.stmtAllocator.create<AttributeRefNode>(
        base, inferred.dotLoc, inferred.spelling, inferred.isEscaped);
  }
  case ExprNode::kCall: {
    // Resolve the callee (e.g. `.hsb_to_rgb`) against the expected result type,
    // then rebuild the call with that concrete callee.
    auto &call = *cast<CallNode>(expr);
    auto *newCallee =
        resolveInferredBaseAttrRef(call.callee, expectedType, shared);
    return shared.stmtAllocator.create<CallNode>(newCallee, call.lparenLoc,
                                                 call.operands, call.rparenLoc);
  }
  case ExprNode::kAttributeRef: {
    // Resolve the base (e.g. `.red` in `.red.opacity`), then rebuild the
    // attribute reference with that concrete base.
    auto &attr = *cast<AttributeRefNode>(expr);
    auto *newBase = const_cast<ExprNode *>(
        resolveInferredBaseAttrRef(attr.base, expectedType, shared));
    return shared.stmtAllocator.create<AttributeRefNode>(
        newBase, attr.dotLoc, attr.spelling, attr.isEscaped);
  }
  case ExprNode::kSubscript: {
    // Resolve the base (e.g. `.alpha_blended` in `.alpha_blended[42]`).
    auto &subscript = *cast<SubscriptNode>(expr);
    auto *newBase =
        resolveInferredBaseAttrRef(subscript.base, expectedType, shared);
    return shared.stmtAllocator.create<SubscriptNode>(
        newBase, subscript.lsquareLoc, subscript.operands,
        subscript.rsquareLoc);
  }
  case ExprNode::kParen: {
    // Peel parentheses, e.g. `(.green)` or `(.hsb_to_rgb)(...)`.
    auto &paren = *cast<ParenNode>(expr);
    auto *newSub = const_cast<ExprNode *>(
        resolveInferredBaseAttrRef(paren.subExpr, expectedType, shared));
    return shared.stmtAllocator.create<ParenNode>(paren.lparenLoc, newSub,
                                                  paren.rparenLoc);
  }
  default:
    llvm_unreachable("unexpected expression in resolveInferredBaseAttrRef");
  }
}

CValue InferredBaseAttrRefUValue::emitAsCValue(IREmitter &emitter,
                                               ExprDest &dest) {
  // If we have the inferred contextual type, resolve this expression.
  ASTType expectedType = dest.getExpectedTypeIfSpecified();
  if (!expectedType) {
    emitter.emitError(expr->getLoc(), "cannot resolve inferred member "
                                      "without a contextual type");
    return {};
  }

  // Resolve the inferred base to a new concrete expression tree and emit it.
  auto *newExpr =
      resolveInferredBaseAttrRef(expr, expectedType, emitter.shared);
  auto result = emitter.emitExpr(newExpr, dest);
  return result.getIfCValue();
}
