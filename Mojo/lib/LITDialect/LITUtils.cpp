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
// This file implements utility functions primarily for parsing, printing and
// verifying LIT related operations and types.
//
//===----------------------------------------------------------------------===//

#include "Mojo/LITDialect/LITUtils.h"
#include "Mojo/HLCFDialect/HLCFOps.h"
#include "Mojo/KGENDialect/KGENInterfaces.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/KGENPogUtils.h"
#include "Mojo/KGENDialect/KGENTypes.h"
#include "Mojo/KGENDialect/KGENUtils.h"
#include "Mojo/KGENDialect/ParameterEvaluator.h"
#include "Mojo/KGENDialect/PropositionFold.h"
#include "Mojo/LITDialect/LITOps.h"
#include "Mojo/LITDialect/LITTypes.h"
#include "Mojo/LITDialect/OriginTrackable.h"
#include "Support/Compiler/OperationUtils.h"
#include "Support/MDialect/ParserUtils.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace M;
using namespace KGEN;
using namespace LIT;

/// Record that a `deinit` argument's value is destroyed when the callee
/// returns or lets an error escape, so lifetime checking does not destroy
/// the value again.
///
/// For example, in `def __deinit__(deinit self)`, a `deinit_mem` `%self`
/// already refers to the storage to mark. A `deinit_in_reg` `%self` is stored
/// into a local slot at entry, so mark that slot instead. A forwarding thunk
/// has no such slot: it passes ownership on to the callee.
void LIT::markDeinitArgumentsDestroyed(FnOp fn, ImplicitLocOpBuilder &builder) {
  for (auto [conv, arg] : llvm::zip(
           fn.getFuncTypeGenerator().getArgConventions(), fn.getArguments())) {
    if (conv == ArgConvention::DeinitMem) {
      OwnershipMarkDestroyedOp::create(builder, arg);
    } else if (conv == ArgConvention::DeinitReg) {
      // When present, the argument spill is in the first few operations of
      // the function prologue, so the scan usually stops almost immediately.
      for (auto store : fn.getBody()->getOps<RefStoreOp>()) {
        if (RefImmutOp::stripRebinds(store.getValue()) != arg)
          continue;
        auto slot = store.getDest().getDefiningOp<VarDeclOp>();
        if (slot && slot.getKind() == VarDeclKind::Arg) {
          OwnershipMarkDestroyedOp::create(builder, slot);
          break;
        }
      }
    }
  }
}

StringRef LIT::getClosureTraitName(ArgConvention convention) {
  switch (convention) {
  case ArgConvention::ImmMem:
    return UNI_CLOSURE_TRAIT_IMM_NAME;
  case ArgConvention::Mut:
    return UNI_CLOSURE_TRAIT_MUT_NAME;
  case ArgConvention::DeinitReg:
  case ArgConvention::DeinitMem:
    return UNI_CLOSURE_TRAIT_DEINIT_NAME;
  default:
    break;
  }
  llvm_unreachable("not a closure self convention");
}

bool LIT::isClosureSelfConvention(ArgConvention convention) {
  return llvm::is_contained(closureSelfConventions, convention);
}

std::optional<ArgConvention>
LIT::argConventionForName(llvm::StringRef spelling) {
  for (ArgConvention convention : closureSelfConventions)
    if (spelling == getUserSyntax(convention))
      return convention;
  return std::nullopt;
}

bool LIT::isClosureTraitName(StringRef name) {
  for (ArgConvention convention : closureSelfConventions)
    if (name.ends_with(getClosureTraitName(convention)))
      return true;
  return false;
}

bool LIT::isMetaType(Type type) {
  type = SugarAttr::strip(type);
  if (auto genType = dyn_cast<GeneratorType>(type))
    return isMetaType(genType.getBody());
  if (auto param = dyn_cast<ParamType>(type))
    return sugarIsa<StructMetaType, AnyTraitType>(param.getParam().getType());
  if (isa<NonStructTypeType, StructMetaType, TraitType, TypeType,
          FnLiteralTypeGeneratorMetaType>(type))
    return true;
  // A plain MetaType wrapping something already meta-classified is itself a
  // metatype too.
  if (auto meta = dyn_cast<MetaType>(type))
    return isMetaType(meta.getType());
  return false;
}
bool LIT::isVariadicOfMetaType(Type type) {
  auto va = sugarDynCast<ParamListType>(type);
  return va && LIT::isMetaType(va.getElementType());
}

bool LIT::isFirstLevelTypeExpr(TypedAttr typeExpr) {
  if (!typeExpr)
    return false;

  auto type = SugarAttr::strip(typeExpr.getType());
  if (auto param = dyn_cast<ParamType>(type)) {
    return sugarIsa<StructMetaMetaType, AnyTraitType,
                    FnLiteralTypeGeneratorMetaMetaType>(
        param.getParam().getType());
  }
  if (isa<StructMetaType, TraitType, NonStructTypeType,
          FnLiteralTypeGeneratorMetaType>(type))
    return true;

  // TypeType is not always a L1 type expression.
  return false;
}

TypedAttr LIT::getEmptyStructValue(Type type) {
  auto structType = sugarDynCast<StructType>(type);
  if (!structType)
    return {};

  // LITStructAttr's type must be a StructType, so a sugared type comes back
  // wrapped in a rebind.
  return ParamOperatorAttr::getRebind(LITStructAttr::get({}, structType), type);
}

bool LIT::isTypeExpr(TypedAttr attr) { return isMetaType(attr.getType()); }
bool LIT::isVariadicOfTypeExpr(TypedAttr attr) {
  auto va = sugarDynCast<ParamListAttr>(attr);
  return va && llvm::all_of(va.getValues(), LIT::isTypeExpr);
}

//===----------------------------------------------------------------------===//
// Parsing and Printing
//===----------------------------------------------------------------------===//

/// Print a (potentially) parametric mutability specifier and then a value.  The
/// forms are: "imm expr", "mut expr", "mut=<expr>, expr" and "muttoimm expr"
/// without quotes.
void LIT::printOriginParamValue(AsmPrinter &p, TypedAttr value) {
  KGENParamPrinter printer = KGENParamPrinter::createDiagnosticPrinter();
  printOriginParamValue(p, value, printer);
}

void LIT::printOriginParamValue(AsmPrinter &p, TypedAttr value,
                                KGENParamPrinter &printer) {
  // If the type is sugared, then we don't want to sugar this operation because
  // round tripping would lose the sugar.
  if (auto castVal = dyn_cast<OriginMutCastAttr>(value)) {
    if (auto type = dyn_cast<OriginType>(value.getType())) {
      if (auto srcType = dyn_cast<OriginType>(castVal.getOperand().getType())) {
        // It is extremely common to have a OriginMutCastAttr cast from known
        // mutable origin to known immutable origin (this happens when borrowed
        // arguments are formed).  So much so that we sugar it.
        if (type.isMutableKnown(false) && srcType.isMutableKnown(true)) {
          p << "muttoimm ";
          // Now that the type is specified, print the origin value itself.
          printer.printParamValue(p, castVal.getOperand());
          return;
        }
      }
    }
  }

  TypedAttr mutability = sugarCast<OriginType>(value.getType()).isMutable();
  if (auto boolAttr = dyn_cast<SIMDAttr>(mutability)) {
    p << (boolAttr.getAsBool() ? "mut " : "imm ");
  } else {
    p << "mut=";
    printer.printParamValue(p, mutability);
    p << ", ";
  }

  // Now that the type is specified, print the origin value itself.
  printer.printParamValue(p, value);
}

void OriginPrinter::printParam(raw_ostream &os, TypedAttr param) const {
  StreamAsmPrinter p(os);
  printParamValue(p, param, {});
}

void OriginPrinter::printDeclRef(raw_ostream &os,
                                 ParamDeclRefAttr declRef) const {
  if (isPrettyPrint())
    os << demangleParameterName(declRef.getName());
  else
    printAsMojoStringLiteral(declRef.getName(), os);
}

ParamDeclRefAttr
OriginPrinter::resolveIndexRef(raw_ostream &os,
                               ParamIndexRefAttr idxRef) const {
  return {};
}

std::optional<llvm::StringRef>
OriginPrinter::resolveImplicitOriginRef(raw_ostream &os,
                                        ImplicitOriginRefAttr originRef) const {
  return std::nullopt;
}

TypedAttr OriginPrinter::prepareSugarParam(raw_ostream &os,
                                           SugarAttr sugar) const {
  return sugar.getExpanded();
}

void OriginPrinter::print(raw_ostream &os, TypedAttr param,
                          bool elideOriginOf) const {
  if (auto originField = dyn_cast<OriginFieldAttr>(param)) {
    if (isa<StaticOriginAttr>(originField.getBase())) {
      if (originField.getField().str() == "__constants__" &&
          originField.getType().isMutableKnown(false)) {
        os << "ImmStaticOrigin";
        return;
      }
    }
  }

  // StaticOriginAttr has no Mojo spelling so we print its IR #lit.static.origin
  if (isa<StaticOriginAttr>(param)) {
    param.print(os, /*elideType=*/true);
    return;
  }

  if (auto originUnion = dyn_cast<OriginUnionAttr>(param)) {
    if (originUnion.getNumOperands() == 0) {
      if (originUnion.getType().isMutableKnown(true))
        os << "MutUnsafeUntrackedOrigin";
      else if (originUnion.getType().isMutableKnown(false))
        os << "ImmUnsafeUntrackedOrigin";
      else {
        os << "UnsafeUntrackedOrigin[";
        printParam(os, originUnion.getType().getIsMutable());
        os << "]";
      }
      return;
    }

    if (!isPrettyPrint())
      os << '{';
    else if (!elideOriginOf)
      os << "origin_of(";

    llvm::interleaveComma(originUnion.getOperands(), os, [&](TypedAttr elt) {
      print(os, elt, /*elideOriginOf=*/true);
    });

    if (!isPrettyPrint())
      os << '}';
    else if (!elideOriginOf)
      os << ')';
    return;
  }

  if (auto mutcast = dyn_cast<OriginMutCastAttr>(param)) {
    if (isPrettyPrint())
      return print(os, mutcast.getOperand(), elideOriginOf);

    if (mutcast.getType().isMutableKnown(false))
      os << "(muttoimm ";
    else
      os << "(mutcast ";
    print(os, mutcast.getOperand(), elideOriginOf);
    os << ")";
    return;
  }

  if (auto anyOrig = dyn_cast<AnyOriginAttr>(param)) {
    if (anyOrig.getType().isMutableKnown(true))
      os << "MutUnsafeAnyOrigin";
    else if (anyOrig.getType().isMutableKnown(false))
      os << "ImmUnsafeAnyOrigin";
    else
      os << "SomeUnsafeAnyOrigin";
    return;
  }

  if (auto comptimeOrig = dyn_cast<ComptimeOriginAttr>(param)) {
    os << "ComptimeOrigin";
    return;
  }

  if (isa<UnknownAttr, SingletonAttr>(param)) {
    os << "_";
    return;
  }

  if (auto sugar = dyn_cast<SugarAttr>(param))
    return print(os, prepareSugarParam(os, sugar), elideOriginOf);

  if (auto poa = dyn_cast<ParamOperatorAttr>(param);
      poa && poa.getOpcode() == POC::Rebind)
    return print(os, poa.getOperand(0), elideOriginOf);

  if (auto originRef = dyn_cast<ImplicitOriginRefAttr>(param)) {
    if (auto argName = resolveImplicitOriginRef(os, originRef)) {
      os << *argName;
      return;
    }
    os << "*[" << originRef.getDepth() << ',' << originRef.getIndex() << "]";
    return;
  }

  // Any other origin, for example a trait witness in a generic function, has
  // no `origin_of` form and prints as a plain parameter.
  if (!isa<OriginFieldAttr, OriginElementAttr, InteriorOriginAttr,
           ParamDeclRefAttr, ParamIndexRefAttr, OriginSubtreeAttr>(param))
    return printParam(os, param);

  // Otherwise, this is a reference to a declaration or parameter.
  if (isPrettyPrint() && !elideOriginOf)
    os << "origin_of(";

  // RAII type to print the closing paren when this scope returns.
  struct ParenPrinter {
    raw_ostream &os;
    bool printParen;
    ~ParenPrinter() {
      if (printParen)
        os << ")";
    }
  };
  ParenPrinter parenGuard{os, isPrettyPrint() && !elideOriginOf};

  if (auto originField = dyn_cast<OriginFieldAttr>(param)) {
    print(os, originField.getBase(), /*elideOriginOf=*/true);
    os << '.' << originField.getField().str();
    return;
  }

  if (auto originElement = dyn_cast<OriginElementAttr>(param)) {
    print(os, originElement.getBase(), /*elideOriginOf=*/true);
    os << '[';
    printParam(os, originElement.getIndex());
    os << ']';
    return;
  }

  if (auto interior = dyn_cast<InteriorOriginAttr>(param)) {
    // Special case the interior origins that CheckLifetimes uses to model
    // subtree origins.
    if (auto name = dyn_cast<StringAttr>(interior.getUserName())) {
      if (name.strref() == subtreeInteriorOriginAttrName) {
        print(os, interior.getBase(), /*elideOriginOf=*/false);
        os << ".subtree";
        return;
      }
    }

    print(os, interior.getBase(), /*elideOriginOf=*/true);
    os << "[";
    printParam(os, interior.getUserName());
    os << "]";
    return;
  }

  if (auto declRef = dyn_cast<ParamDeclRefAttr>(param)) {
    printDeclRef(os, declRef);
    return;
  }

  if (auto indexRef = dyn_cast<ParamIndexRefAttr>(param)) {
    if (auto declRef = resolveIndexRef(os, indexRef))
      print(os, declRef, elideOriginOf);
    else
      printParam(os, param);
    return;
  }

  if (auto subtree = dyn_cast<OriginSubtreeAttr>(param)) {
    print(os, subtree.getBase(), /*elideOriginOf=*/false);
    os << ".subtree";
    return;
  }

  llvm::errs() << param << "\n";
  llvm_unreachable("unknown origin parameter");
}

/// Given a subtree origin (a~), return an interior origin (a["magicname"]) that
/// we can use for analysis of an interior origin that might be contained within
/// it.  This is used by CheckLifetimes to model subtree origins.
InteriorOriginAttr LIT::getInteriorForSubtreeOrigin(OriginSubtreeAttr subtree) {
  auto result =
      InteriorOriginAttr::get(subtree.getBase(), subtreeInteriorOriginAttrName);
  // In general x["foo"] might not return an InteriorOrigin, because when x is a
  // union or mutcast, things get folded and rearranged. However, we know that
  // the input here is to something that already had been folded when forming
  // the subtree.
  return cast<InteriorOriginAttr>(result);
}

void LIT::forEachInteriorOrigin(
    TypedAttr origin, llvm::function_ref<void(InteriorOriginAttr)> fn) {
  origin.walk([&](Attribute nested) {
    if (auto interior = dyn_cast<InteriorOriginAttr>(nested))
      fn(interior);
    else if (auto subtree = dyn_cast<OriginSubtreeAttr>(nested))
      fn(getInteriorForSubtreeOrigin(subtree));
  });
}

std::optional<bool> LIT::getDefaultArgumentAccess(ArgConvention convention) {
  switch (convention) {
  // Immutable and shared references permit reads.
  case ArgConvention::ImmReg:
  case ArgConvention::ImmMem:
  case ArgConvention::Ref:
  case ArgConvention::PackImmMem:
    return false;
  // Exclusive references permit reads and writes.
  case ArgConvention::Mut:
  case ArgConvention::MutRef:
  case ArgConvention::PackMut:
    return true;
  // Owned and compiler-generated slots cannot have access refinements.
  case ArgConvention::OwnedReg:
  case ArgConvention::DeinitReg:
  case ArgConvention::OwnedMem:
  case ArgConvention::DeinitMem:
  case ArgConvention::ByRefResult:
  case ArgConvention::ByRefError:
  case ArgConvention::PackOwnedMem:
  case ArgConvention::Unresolved:
    return std::nullopt;
  }
  llvm_unreachable("unknown argument convention");
}

// Return the set whose root matches `root`, or null when that root retains its
// default access.
static OriginAccessSetAttr findAccessSet(FuncType type, TypedAttr root) {
  auto metadata = cast<FnOriginMetadataAttr>(type.getMetadata());
  for (OriginAccessSetAttr set : metadata.getAccessSets())
    if (isEqualCanon(set.getRoot(), root))
      return set;
  return {};
}

// Return whether one effective access is permitted by an expected access.
static bool isAccessSubset(TypedAttr actual, TypedAttr expected) {
  bool actualIsMutable =
      cast<OriginType>(actual.getType()).isMutableKnown(true);
  bool expectedIsMutable =
      cast<OriginType>(expected.getType()).isMutableKnown(true);
  return (!actualIsMutable || expectedIsMutable) &&
         isUnspecializedOriginWithin(OriginMutCastAttr::strip(actual),
                                     OriginMutCastAttr::strip(expected));
}

bool LIT::areArgumentAccessesSubtype(FuncType actual, size_t actualIndex,
                                     FuncType expected, size_t expectedIndex) {
  auto actualRef = dyn_cast<RefType>(actual.getArgument(actualIndex));
  auto expectedRef = dyn_cast<RefType>(expected.getArgument(expectedIndex));

  for (OriginAccessSetAttr expectedSet :
       cast<FnOriginMetadataAttr>(expected.getMetadata()).getAccessSets()) {
    if (auto ref = dyn_cast<ImplicitOriginRefAttr>(expectedSet.getRoot());
        ref && ref.getIndex() != expectedIndex)
      continue;

    TypedAttr actualRoot = expectedSet.getRoot();
    if (expectedRef &&
        isEqualCanon(expectedSet.getRoot(), expectedRef.getOrigin())) {
      if (!actualRef)
        return false;
      actualRoot = actualRef.getOrigin();
    }

    OriginAccessSetAttr actualSet = findAccessSet(actual, actualRoot);
    if (!actualSet) {
      // An absent set contributes the root's default access.
      bool isMutable =
          cast<OriginType>(actualRoot.getType()).isMutableKnown(true);
      if (actualRef && isEqualCanon(actualRoot, actualRef.getOrigin())) {
        auto defaultAccess =
            getDefaultArgumentAccess(actual.getArgConvention(actualIndex));
        if (!defaultAccess)
          return false;
        isMutable = *defaultAccess;
      }
      TypedAttr defaultAccess =
          isMutable ? actualRoot : OriginMutCastAttr::get(actualRoot, false);
      if (llvm::none_of(expectedSet.getAccesses(), [&](TypedAttr access) {
            return isAccessSubset(defaultAccess, access);
          }))
        return false;
      continue;
    }

    // Empty sets represent no access and are subsets of every contract.
    for (TypedAttr actualAccess : actualSet.getAccesses())
      if (llvm::none_of(expectedSet.getAccesses(), [&](TypedAttr access) {
            return isAccessSubset(actualAccess, access);
          }))
        return false;
  }
  return true;
}

ParseResult LIT::parseOriginParamValue(AsmParser &p, TypedAttr &result) {
  OriginType type;
  // Parse the pretty type specifier if present.
  if (succeeded(p.parseOptionalKeyword("imm"))) {
    type = OriginType::get(p.getContext(), false);
  } else if (succeeded(p.parseOptionalKeyword("mut"))) {
    // !lit.ref<T, mut origin>    ==> mutable
    TypedAttr mutability;
    if (failed(p.parseOptionalEqual())) {
      mutability = SIMDAttr::getScalarBool(p.getContext(), true);
    } else {
      // !lit.ref<T, mut=expr, origin  ==> parametric
      if (parseScalarBoolParamValue(p, mutability) || p.parseComma())
        return failure();
    }
    type = OriginType::get(mutability);
  } else if (succeeded(p.parseOptionalKeyword("muttoimm"))) {
    // Operand is mutable, casted to immutable.
    if (KGEN::parseParamValue(p, result, OriginType::get(p.getContext(), true)))
      return failure();
    result = OriginMutCastAttr::get(result, false);
    return success();
  } else {
    // If none of "mut/imm/muttoimm" are specified, it may be an "ugly" style.
    // This is useful to support for Mojo composability.
    return p.parseAttribute(result);
  }

  // Ok, we found the type of the origin, parse the value next.
  return KGEN::parseParamValue(p, result, type);
}

void LIT::printNestedSymbolReference(raw_ostream &os, SymbolRefAttr symbol) {
  os << symbol.getRootReference().strref();
  for (FlatSymbolRefAttr nestedRef : symbol.getNestedReferences())
    os << "::" << nestedRef.getValue();
}

ParseResult LIT::parseOptionalDefaultValue(AsmParser &p, TypedAttr &defaultVal,
                                           Type type, bool hasAddress) {
  if (hasAddress)
    if (auto ref = dyn_cast<RefType>(type))
      type = ref.getElementType();
  return KGEN::parseOptionalDefaultValue(p, defaultVal, type);
}

void LIT::printOptionalDefaultValue(AsmPrinter &p, TypedAttr defaultVal,
                                    Type type, bool hasAddress) {
  if (hasAddress)
    if (auto ref = dyn_cast<RefType>(type))
      type = ref.getElementType();
  KGEN::printOptionalDefaultValue(p, defaultVal, type);
}

ParseResult LIT::parseOriginSet(AsmParser &p,
                                SmallVectorImpl<TypedAttr> &lifetimes) {
  OptionalParseResult result = parseOptionalOriginSet(p, lifetimes);
  if (!result.has_value())
    return p.emitError(p.getCurrentLocation(), "expected a '{'");
  return *result;
}

OptionalParseResult
LIT::parseOptionalOriginSet(AsmParser &p,
                            SmallVectorImpl<TypedAttr> &lifetimes) {
  if (failed(p.parseOptionalLBrace()))
    return std::nullopt;
  if (succeeded(p.parseOptionalRBrace()))
    return mlir::success();

  auto parseLifetime = [&]() -> ParseResult {
    TypedAttr mut;
    if (succeeded(p.parseOptionalKeyword("mut")))
      mut = SIMDAttr::getScalarBool(p.getContext(), true);
    else if (succeeded(p.parseOptionalKeyword("imm")))
      mut = SIMDAttr::getScalarBool(p.getContext(), false);
    else if (p.parseLParen() || parseScalarBoolParamValue(p, mut) ||
             p.parseRParen())
      return failure();
    return parseParamValue(p, lifetimes.emplace_back(), OriginType::get(mut));
  };
  if (p.parseCommaSeparatedList(parseLifetime))
    return failure();
  return p.parseRBrace();
}

void LIT::printOriginSet(AsmPrinter &p, ArrayRef<TypedAttr> lifetimes) {
  p << '{';
  auto printLifetime = [&](TypedAttr origin) {
    auto type = cast<OriginType>(origin.getType());
    TypedAttr mut = type.isMutable();
    // If the mutability is known, pretty print it. Otherwise, print the
    // parametric mutability expression within parens.
    if (auto known = dyn_cast<SIMDAttr>(mut)) {
      p << (known.getAsBool() ? "mut" : "imm");
    } else {
      p << '(';
      printParamValue(p, mut);
      p << ')';
    }
    p << ' ';
    printParamValue(p, origin);
  };
  llvm::interleaveComma(lifetimes, p, printLifetime);
  p << '}';
}

// Parse an optional replacement-access list.
OptionalParseResult LIT::parseOptionalOriginAccessSets(
    AsmParser &p, SmallVectorImpl<OriginAccessSetAttr> &accessSets) {
  if (failed(p.parseOptionalKeyword("accesses")))
    return std::nullopt;

  auto parseAccessSet = [&]() -> ParseResult {
    TypedAttr root;
    bool parenthesized = succeeded(p.parseOptionalLParen());
    if (parseOriginParamValue(p, root) || (parenthesized && p.parseRParen()) ||
        p.parseColon())
      return failure();

    SmallVector<TypedAttr> accesses;
    if (p.parseCommaSeparatedList(AsmParser::Delimiter::Square, [&] {
          return parseOriginParamValue(p, accesses.emplace_back());
        }))
      return failure();
    accessSets.push_back(
        OriginAccessSetAttr::get(p.getContext(), root, accesses));
    return success();
  };

  if (p.parseCommaSeparatedList(AsmParser::Delimiter::Square, parseAccessSet))
    return failure();
  return mlir::success();
}

// Print the replacement-access list attached to a function type or operation.
void LIT::printOriginAccessSets(AsmPrinter &p,
                                ArrayRef<OriginAccessSetAttr> accessSets) {
  p << "accesses[";
  llvm::interleaveComma(accessSets, p, [&](OriginAccessSetAttr set) {
    TypedAttr root = OriginType::stripMutCastAndRebind(set.getRoot());
    // Opaque attributes may consume the following colon as an explicit type
    // annotation. Parentheses distinguish the access-set delimiter.
    bool parenthesize =
        !isa<ImplicitOriginRefAttr, ParamIndexRefAttr, ParamDeclRefAttr>(root);
    if (parenthesize)
      p << '(';
    printOriginParamValue(p, set.getRoot());
    if (parenthesize)
      p << ')';
    p << ": [";
    llvm::interleaveComma(set.getAccesses(), p, [&](TypedAttr access) {
      printOriginParamValue(p, access);
    });
    p << ']';
  });
  p << ']';
}

bool LIT::isEmptyOriginSet(TypedAttr attr) {
  if (!attr)
    return true;
  if (auto set = dyn_cast<OriginSetAttr>(attr))
    return set.getOperands().empty();
  return false;
}

void LIT::printFnType(AsmPrinter &p, FuncType signature) {
  FnOriginMetadataAttr metadata =
      ::cast<FnOriginMetadataAttr>(signature.getMetadata());
  if (unsigned numOriginDecls = metadata.getNumImplicitOriginDecls())
    p << '[' << numOriginDecls << ']';
  if (!isEmptyOriginSet(metadata.getCaptureOrigins())) {
    p << ':';
    printParamValue(p, metadata.getCaptureOrigins());
    p << ':';
  }
  if (signature.getDefinesInteriorOrigins())
    p << "defines_interior_origins";
  if (metadata.getNestedOriginAccess() != NestedOriginAccess::Unrestricted) {
    if (signature.getDefinesInteriorOrigins())
      p << ' ';
    p << (metadata.getNestedOriginAccess() == NestedOriginAccess::ReadOnly
              ? "no_nested_origin_exclusivity"
              : "no_nested_origin_access");
  }

  PogListAttr argListAttr = signature.getArgListAttrs();
  PassingKindPrinter passingKindPrinter(p, argListAttr, '|');
  auto printElt = [&](unsigned i) {
    passingKindPrinter.printOptionalStarSlash(i);

    StringAttr argName = signature.getArgName(i);
    if (!argName.empty()) {
      p.printString(argName);
      p << ": ";
    }

    p << signature.getArgument(i);
    ArgConvention argConv = signature.getArgConvention(i);
    VariadicKind variadicness = argListAttr.getVariadicKind(i);
    if (variadicness == VariadicKind::PosVarArg ||
        variadicness == VariadicKind::PackVarArg) {
      assert(
          argConv == ArgConvention::ImmMem || argConv == ArgConvention::Mut ||
          argConv == ArgConvention::OwnedMem ||
          argConv == ArgConvention::OwnedReg || getPackEltConvention(argConv));
      argConv = signature.getVariadicConvention(i);
    }
    printConventionAndVariadicness(p, argConv, variadicness);
    printOptionalDefaultValue(p, argListAttr.getDefault(i),
                              signature.getArgument(i), hasAddress(argConv));

    // Check if we are at the end; if so, we might still have to print a '/'.
    passingKindPrinter.printOptionalTrailingSlash(i);
  };

  printSignatureValues(p, printElt, signature.getValues(),
                       signature.getArgConventions(), signature.getFnEffects(),
                       /*optionalResultList=*/false);
  if (!metadata.getAccessSets().empty()) {
    p << ' ';
    printOriginAccessSets(p, metadata.getAccessSets());
  }
  assert(argListAttr.getBodyConstraints().empty());
}

//===----------------------------------------------------------------------===//
// MangledSymbol
//===----------------------------------------------------------------------===//

MangledSymbol MangledSymbol::mangle(mlir::SymbolOpInterface op) {
  MangledSymbol out;
  // The parser mangles the argument types into the symbol name.
  size_t firstParen = op.getName().find('(');
  if (firstParen == std::string::npos)
    firstParen = op.getName().size();
  // Get the name of the func.
  out.symName =
      StringAttr::get(op.getContext(), op.getName().take_front(firstParen));
  out.identifier = StringAttr::get(
      op->getContext(),
      op.getName().take_front(op.getName().find_first_of("[(")));

  auto signatureStr =
      StringAttr::get(op.getContext(), op.getName().drop_front(firstParen));
  // If the operation is function-like, we can get its signature. However, using
  // it for name mangling breaks a lot of things right now.
  // TODO(10920): We have to re-evaluate if we want to have the parser doing
  //   some of this, or if we want to mangle it here.
  if (auto funcLike = dyn_cast<FuncInterface>(op.getOperation()))
    out.signature = funcLike.getFunctionType();
  else
    out.signature = nullptr;

  // Grab parent structs/modules/etc., add them in order from in -> out (they'll
  // be added to the name from out->in).
  Operation *parentOp = op;
  while ((parentOp = parentOp->getParentOp())) {
    TypeSwitch<Operation *>(parentOp)
        .Case([&](StructDeclOp op) {
          out.structNames.push_back(op.getNameAttr());
        })
        .Case([&](TraitDeclOp op) {
          out.structNames.push_back(op.getNameAttr());
        })
        .Case([&](ExtensionDeclOp op) {
          out.structNames.push_back(op.getNameAttr());
        })
        .Case<FileModuleOp, PackageOp>(
            [&](auto op) { out.moduleNames.push_back(op.getNameAttr()); });
  }
  std::reverse(out.structNames.begin(), out.structNames.end());
  std::reverse(out.moduleNames.begin(), out.moduleNames.end());

  std::string mangledName;
  llvm::raw_string_ostream nameStream(mangledName);
  // Emit the parent module and struct names. Module names are prefixed with `$`
  // - which provides a signal for what's a module vs struct when demangling.
  for (auto name : llvm::concat<StringAttr>(out.moduleNames, out.structNames))
    nameStream << name.getValue() << "::";
  // Finally, function name and argument types. Use the string coming out of the
  // parser rather than the actual function type.
  nameStream << out.symName.getValue() << signatureStr.getValue();

  out.mangled = StringAttr::get(op.getContext(), mangledName);
  return out;
}

/// Parse a mangled signature from `typeStr`. Expects a signature that looks
/// like `(type1,type2)rtype1,rtype2`.
static FailureOr<FunctionType> parseMangledSignature(MLIRContext *ctx,
                                                     StringRef typeStr) {
  SmallVector<Type> inputTypes, resultTypes;
  SmallVector<Type> *typeVec = &inputTypes;
  if (typeStr.empty())
    return FunctionType{};

  // Drop the first '(' if there is one.
  if (typeStr.starts_with("("))
    typeStr = typeStr.drop_front();

  // If the first thing in the string is the closing paren, move straight to
  // result types.
  if (typeStr.starts_with(")")) {
    typeStr = typeStr.drop_front();
    typeVec = &resultTypes;
  }

  // Now, parse the type string.
  while (!typeStr.empty()) {
    size_t numBytes = 0;
    Type t = mlir::parseType(typeStr, ctx, &numBytes);
    if (!t)
      return failure();

    typeVec->push_back(t);
    typeStr = typeStr.drop_front(numBytes);
    // Drop the comma.
    if (typeStr.starts_with(","))
      typeStr = typeStr.drop_front();

    // If we have reached the closing paren, then skip it and parse any
    // leftovers into the result types.
    if (typeStr.starts_with(")")) {
      typeStr = typeStr.drop_front();
      typeVec = &resultTypes;
    }
  }

  return FunctionType::get(ctx, inputTypes, resultTypes);
}

FailureOr<MangledSymbol> MangledSymbol::demangle(StringAttr mangled,
                                                 bool parseSignature) {
  MangledSymbol out;
  out.mangled = mangled;
  StringRef m = mangled.getValue();
  // We'll first tokenize the owning module and structs.
  size_t separator = m.find("::");
  size_t firstOpen = m.find_first_of("([");
  for (; separator != std::string::npos && separator < firstOpen;
       separator = m.find("::"), firstOpen = m.find_first_of("([")) {
    StringRef current = m.take_front(separator);
    // Drop until the separator.
    m = m.drop_front(separator);
    // Skip past the separator as well (if it exists).
    m.consume_front("::");
    // FIXME: Can't distinguish between struct and modules, but does it matter?
    out.moduleNames.push_back(StringAttr::get(mangled.getContext(), current));
  }
  // Get the name of the func and the types of its arguments.
  StringRef nameWithParameters = m.take_front(m.find('('));
  StringRef nameWithoutParameters = m.take_front(firstOpen);

  out.symName = StringAttr::get(mangled.getContext(), nameWithParameters);
  out.identifier = StringAttr::get(mangled.getContext(), nameWithoutParameters);

  size_t firstParen = m.find('(');
  if (firstParen == std::string::npos)
    firstParen = m.size();

  // If there's no parenthesis here, don't even parse out the signature.
  if (firstParen == m.size()) {
    out.signature = nullptr;
    return out;
  }

  // If there are more mangled symbols, then there are Mojo types we cannot
  // parse in general.
  if (separator != std::string::npos)
    return out;

  if (!parseSignature)
    return out;

  // If we *have* a signature, parse it out.
  FailureOr<FunctionType> sigOr =
      parseMangledSignature(mangled.getContext(), m.drop_front(firstParen));
  if (failed(sigOr))
    return failure();

  out.signature = *sigOr;
  return out;
}

llvm::raw_ostream &LIT::operator<<(raw_ostream &os, const MangledSymbol &ms) {
  os << "Mangled: \"";
  // Need to escape the mangled string, it might have some characters that
  // terminals don't like.
  llvm::printEscapedString(ms.mangled.getValue(), os);
  os << "\" - ";
  os << "Modules: [";
  llvm::interleaveComma(ms.moduleNames, os);
  os << "], Structs: [";
  llvm::interleaveComma(ms.structNames, os);
  os << "], Symbol: " << ms.symName;
  os << ", Identifier: " << ms.identifier;
  os << ", Signature: ";
  if (ms.signature)
    os << ms.signature;
  else
    os << "(none)";
  return os;
}

//===----------------------------------------------------------------------===//
// ParameterEvaluationContext
//===----------------------------------------------------------------------===//

void LIT::sortAndDeduplicateTraitSymbols(
    SmallVectorImpl<TraitSymbolAttr> &symbols) {
  llvm::sort(symbols, [&](TraitSymbolAttr ta, TraitSymbolAttr tb) {
    SymbolRefAttr a = ta.getSymbol();
    SymbolRefAttr b = tb.getSymbol();

    if (a.getRootReference() != b.getRootReference())
      return a.getRootReference().getValue() < b.getRootReference().getValue();
    // Compare each segment of the symbols in dictionary order.
    ArrayRef<FlatSymbolRefAttr> aSegments = a.getNestedReferences();
    ArrayRef<FlatSymbolRefAttr> bSegments = b.getNestedReferences();
    for (auto [aSeg, bSeg] : llvm::zip(aSegments, bSegments)) {
      if (aSeg != bSeg)
        return aSeg.getValue() < bSeg.getValue();
    }
    if (aSegments.size() != bSegments.size())
      return aSegments.size() < bSegments.size();

    // Same symbol, then must have the same number of parameter value, compare
    // each parameter lexicographically.
    assert(ta.getParamValues().size() == tb.getParamValues().size());
    for (auto [aVal, bVal] :
         llvm::zip_equal(ta.getParamValues(), tb.getParamValues())) {
      if (aVal != bVal)
        return ParameterAttr::compare(aVal, bVal);
    }
    return false;
  });
  symbols.erase(std::unique(symbols.begin(), symbols.end()), symbols.end());
}

SmallVector<ConstraintAttr> LIT::getTraitConstraintsInSymbolOrder(
    MLIRContext *context, ArrayRef<TraitSymbolAttr> symbols,
    const DenseMap<TraitSymbolAttr, ConstraintAttr> &constraintMap) {
  if (constraintMap.empty())
    return {};

  SmallVector<ConstraintAttr> constraints;
  constraints.reserve(symbols.size());
  for (TraitSymbolAttr symbol : symbols) {
    if (auto it = constraintMap.find(symbol); it != constraintMap.end()) {
      constraints.push_back(it->second);
    } else {
      // FIXME(MOCO-4250): `True` is wrong, should be inherited from parents.
      constraints.push_back(getUnconditionalConstraint(context));
    }
  }
  return constraints;
}

std::optional<ParameterEvaluator>
LIT::populateTraitBindingEvaluator(TraitSymbolAttr traitSymbol,
                                   TraitDeclOp traitDecl) {
  // Must be the same trait.
  assert(getFullyResolvedSymbolRef(traitDecl) == traitSymbol.getSymbol());

  // No need to populate the evaluator if the trait symbol has no param values.
  // This should be the common case before we expose parametric trait support to
  // users.
  // NOTE: Normally the signature should have at least one param for Self, but
  // could be empty when the function is called when signature resolving the
  // trait.
  if (traitDecl.getSignature().getParamTypes().size() <= 1)
    return std::nullopt;

  // The decl has an extra Self type parameter.
  assert(traitSymbol.getParamValues().size() + 1 ==
         traitDecl.getSignature().getParamTypes().size());
  ParameterEvaluator evaluator;
  for (size_t i = 0; i < traitSymbol.getParamValues().size(); i++) {
    evaluator.setDeclBinding(traitDecl.getSignature().getParamName(i),
                             traitSymbol.getParamValues()[i]);
  }
  return evaluator;
}

void LIT::canonicalizeTraitCompositionSymbols(
    SmallVectorImpl<TraitSymbolAttr> &symbols,
    llvm::function_ref<TraitDeclOp(SymbolRefAttr)> traitDeclResolver) {
  // TODO: closure trait need to be deduped differently.
  // Pull in the entire ancestor chain.
  DenseSet<TraitSymbolAttr> seen;
  for (TraitSymbolAttr symbol : symbols) {
    if (!seen.insert(symbol).second)
      continue;

    TraitDeclOp traitOp = traitDeclResolver(symbol.getSymbol());
    auto paramEvaluator = populateTraitBindingEvaluator(symbol, traitOp);

    TraitType canonTrait = traitOp.getCanonicalTrait();
    if (paramEvaluator)
      canonTrait = paramEvaluator->replace(canonTrait);

    // Only one level of parent lookup is needed because parentTypes always
    // include their entire ancestor chain.
    ArrayRef<TraitSymbolAttr> parentSymbols = canonTrait.getSymbols();
    seen.insert(parentSymbols.begin(), parentSymbols.end());
  }
  symbols.assign(seen.begin(), seen.end());

  sortAndDeduplicateTraitSymbols(symbols);
}

FailureOr<TypedAttr> LIT::simplifyConformsToAgainstTypeValue(
    TypeConformsToTraitAttr conformsTo,
    llvm::function_ref<TraitDeclOp(SymbolRefAttr)> traitDeclResolver) {
  auto traitSymbolsOr = conformsTo.getTraitSymbols();
  if (!traitSymbolsOr)
    return failure();

  TypedAttr typeValues =
      getCanonicalAttr(UpcastAttr::strip(conformsTo.getTypeValue()));
  Type valueType = typeValues.getType();
  // A symbolic pack (e.g. `*Ts`) carries a param-list type; conformance of the
  // whole pack is governed by its element trait bound, so consult the element
  // type. A concrete list is disaggregated into scalar conjuncts upon
  // construction and never reaches here as a list.
  if (auto paramListType = sugarDynCast<ParamListType>(valueType))
    valueType = paramListType.getElementType();
  auto traitType = sugarDynCast<TraitType>(valueType);
  if (!traitType)
    return failure();

  DenseSet<TraitSymbolAttr> symbolSet(traitType.getSymbols().begin(),
                                      traitType.getSymbols().end());
  for (TraitSymbolAttr toCheck : *traitSymbolsOr) {
    if (!symbolSet.contains(toCheck))
      return failure();
  }

  return {SIMDAttr::getScalarBool(conformsTo.getContext(), true)};
}

static LIT::StructType getStructTypeForTypeValue(TypedAttr typeValue) {
  auto typeParam = sugarDynCast<TypeParamAttr>(typeValue);
  if (!typeParam)
    return nullptr;
  return sugarDynCast<LIT::StructType>(typeParam.getTypeValue());
}

TypedAttr LIT::foldDowncastToStructType(DowncastAttr downcast) {
  if (auto structTp = getStructTypeForTypeValue(downcast.getInputTypeValue()))
    // FIXME: We should raise an error when the resolved struct type does not
    // conform to the downcast traits. The folding below is unsafe.
    return TypeParamAttr::get(structTp, downcast.getType());
  return {};
}

FailureOr<ResolvedStructHandle>
LITSymTabEvaluationContext::resolveStructOp(TypedAttr typeValue,
                                            bool acceptAsync) {
  // LITSymTabEvaluationContext does not support async concretization, so
  // acceptAsync is ignored - we always return the generator.

  // First try to resolve a LIT struct decl.
  if (auto structType = getStructTypeForTypeValue(typeValue)) {
    if (auto decl = symtab.lookupSymbolIn<StructDeclOp>(
            module, structType.getSymbol())) {
      return ResolvedStructHandle{
          cast<StructDeclInterface>(decl.getOperation()),
          structType.getParamValues(), nullptr,
          /*instance=*/nullptr};
    }
  }
  // Otherwise, fall back to KGEN struct resolution.
  return SymTabEvaluationContext::resolveStructOp(typeValue, acceptAsync);
}

FuncInterface
LITSymTabEvaluationContext::resolveFunctionDecl(SymbolRefAttr symbol) {
  // Functions in the LIT phase are `lit.fn` ops; if not yet lowered to a
  // `kgen.generator`, fall back to the base lookup.
  if (auto fn = symtab.lookupSymbolIn<FnOp>(module, symbol))
    return fn;
  return SymTabEvaluationContext::resolveFunctionDecl(symbol);
}

FailureOr<TypedAttr> LITSymTabEvaluationContext::evaluateContextSpecific(
    ContextuallyEvaluatedAttrInterface attr) {
  TypedAttr typedAttr = dyn_cast<TypedAttr>((Attribute)attr);

  // Handle TypeConformsToTraitAttr.
  if (auto conformsTo =
          sugarDynCastIfPresent<TypeConformsToTraitAttr>(typedAttr)) {
    auto traitDeclResolver = [&](SymbolRefAttr symbol) -> TraitDeclOp {
      return symtab.lookupSymbolIn<TraitDeclOp>(module, symbol);
    };

    // Try LIT-specific trait type folding first, then fall back to
    // constraint-aware struct resolution.
    FailureOr<TypedAttr> result =
        simplifyConformsToAgainstTypeValue(conformsTo, traitDeclResolver);
    if (succeeded(result))
      return result;

    return conformsTo.evaluateWithContext(*this);
  }

  // Handle DowncastAttr.
  if (auto downcast = sugarDynCastIfPresent<DowncastAttr>(typedAttr)) {
    if (auto structTp =
            getStructTypeForTypeValue(downcast.getInputTypeValue())) {
      // FIXME: We should raise an error when the resolved struct type does not
      // conforms to the downcast traits. The folding below is unsafe.
      return TypeParamAttr::get(structTp, downcast.getType());
    }

    auto toTrait = sugarDynCast<TraitType>(downcast.getType());

    // Extract source trait from the input type value.
    Type fromType = downcast.getInputTypeValue().getType();
    TraitType fromTrait = sugarDynCast<TraitType>(fromType);
    if (auto paramTrait = sugarDynCast<ParamType>(fromType);
        !fromTrait && paramTrait) {
      // if this is a !param<:anytrait<trait>, trait_val>, we can still get a
      // loosest bound from the trait meta type.
      if (auto anyTrait =
              sugarDynCast<AnyTraitType>(paramTrait.getParam().getType())) {
        fromTrait = anyTrait.getTraitType();
      }
      return failure();
    }

    if (!toTrait || !fromTrait)
      return failure();

    llvm::SmallDenseSet<TraitSymbolAttr, 16> fromSymbols(
        fromTrait.getSymbols().begin(), fromTrait.getSymbols().end());
    bool fromImpliesTo =
        llvm::all_of(toTrait.getSymbols(), [&](TraitSymbolAttr symbol) {
          return fromSymbols.contains(symbol);
        });
    if (fromImpliesTo) {
      // If we are downcasting a more-refined trait to a less-refined trait,
      // this is actually an upcast.
      return UpcastAttr::get(downcast.getType(), downcast.getInputTypeValue());
    } else {
      SmallVector<TraitSymbolAttr> allTraitSymbols(fromTrait.getSymbols());
      llvm::append_range(allTraitSymbols, toTrait.getSymbols());
      sortAndDeduplicateTraitSymbols(allTraitSymbols);

      auto allTraits = TraitType::get(attr.getContext(), allTraitSymbols, {});

      auto ret = UpcastAttr::get(
          downcast.getType(),
          DowncastAttr::get(allTraits, downcast.getInputTypeValue()));

      return ret;
    }
  }

  // Delegate to parent class for other context-specific handling.
  return SymTabEvaluationContext::evaluateContextSpecific(attr);
}

//===----------------------------------------------------------------------===//
// IndexToDeclRefRemapper
//===----------------------------------------------------------------------===//

Attribute IndexToDeclRefRemapper::tryReplace(Attribute attr, size_t depth) {
  if (auto ref = dyn_cast<ParamIndexRefAttr>(attr)) {
    if (ref.getDepth() == depth) {
      return ParamDeclRefAttr::get(paramListAttr.getName(ref.getIndex()),
                                   replaceImpl(ref.getType(), depth));
    }
  }

  return nullptr;
}

//===----------------------------------------------------------------------===//
// TraitSelfBinder
//===----------------------------------------------------------------------===//

Attribute TraitSelfBinder::tryReplace(Attribute attr, size_t depth) {
  // Replace a reference to $(0,0) with the new selfValue.
  auto paramRef = dyn_cast<ParamIndexRefAttr>(attr);
  if (!paramRef || paramRef.getIndex() != 0 ||
      // Check to see if this is a param ref referring to our Self or some
      // other Self (perhaps in a signature parameter-value that declares its
      // own self or something), see PSTIAIRAID.
      paramRef.getDepth() + 1 != depth)
    return {};
  return selfValue;
}

FnTypeGeneratorType
TraitSelfBinder::bindTraitFnSignature(FnTypeGeneratorType sig) {
  SmallVector<Type> inputTypes(sig.getInputParamTypes());
  inputTypes[0] = ParamType::get(selfValue);

  sig = FnTypeGeneratorType::get(inputTypes, sig.getBodyFnType(),
                                 sig.getParamListAttrs());
  return replace(sig);
}

//===----------------------------------------------------------------------===//
// ImplicitOriginRefAttrReplacer
//===----------------------------------------------------------------------===//

Attribute ImplicitOriginToNameRefAttrReplacer::tryReplace(Attribute attr,
                                                          size_t depth) {
  auto implicitOriginRef = dyn_cast<ImplicitOriginRefAttr>(attr);
  if (!implicitOriginRef || implicitOriginRef.getDepth() != depth)
    return nullptr;

  auto it = implicitOriginToNewParamRef.find(implicitOriginRef);
  if (it != implicitOriginToNewParamRef.end())
    return it->second;

  auto originName = StringAttr::get(ctx, llvm::utostr(originDecls.size()) +
                                             "_unnamed`" + namePostfix);
  originDecls.push_back(
      ParamDeclAttr::get(originName, implicitOriginRef.getType()));
  auto originParamRef =
      ParamDeclRefAttr::get(originName, implicitOriginRef.getType());
  implicitOriginToNewParamRef.insert({implicitOriginRef, originParamRef});
  return originParamRef;
}

//===----------------------------------------------------------------------===//
// OriginDeclRemapper
//===----------------------------------------------------------------------===//

NameToImplicitOriginRefRemapper::NameToImplicitOriginRefRemapper(
    ArrayRef<ParamDeclAttr> originDecls, size_t depthOffset)
    : depthOffset(depthOffset) {
  for (auto [index, decl] : llvm::enumerate(originDecls))
    mapping.try_emplace(decl.getName().strref(), index);
}

Attribute NameToImplicitOriginRefRemapper::tryReplace(Attribute attr,
                                                      size_t depth) {
  auto ref = dyn_cast<ParamDeclRefAttr>(attr);
  if (!ref)
    return nullptr;
  // If it's in the mapping, then we know it's an *origin* param ref, so no
  // need to check its type.
  auto it = mapping.find(ref.getName());
  if (it == mapping.end())
    return nullptr;
  return ImplicitOriginRefAttr::get(depth - depthOffset, it->second,
                                    ref.getType());
}

//===----------------------------------------------------------------------===//
// Constraint Implication
//===----------------------------------------------------------------------===//

TypedAttr LIT::buildAssumptions(ArrayRef<TypedAttr> propositions,
                                MLIRContext *ctx) {
  if (propositions.empty())
    return SIMDAttr::getScalarBool(ctx, true);
  if (propositions.size() == 1)
    return getCanonicalAttr(propositions.front());
  return ParamOperatorAttr::get(POC::And, propositions);
}

TypedAttr LIT::buildAssumptions(ArrayRef<ConstraintAttr> constraints,
                                MLIRContext *ctx) {
  SmallVector<TypedAttr> propositions = llvm::map_to_vector(
      constraints, [](ConstraintAttr c) { return c.getProposition(); });
  return buildAssumptions(propositions, ctx);
}

TypedAttr LIT::conjoinAssumptions(TypedAttr lhs, TypedAttr rhs) {
  if (isTriviallyTrueProposition(rhs))
    return lhs;
  if (isTriviallyTrueProposition(lhs))
    return rhs;
  return ParamOperatorAttr::get(POC::And, {lhs, rhs});
}

TypedAttr LIT::conjoinAssumptions(TypedAttr assumptions,
                                  ArrayRef<ConstraintAttr> constraints) {
  if (constraints.empty())
    return assumptions;
  if (isTriviallyTrueProposition(assumptions))
    return buildAssumptions(constraints, constraints.front().getContext());
  SmallVector<TypedAttr> operands{assumptions};
  for (ConstraintAttr constraint : constraints)
    operands.push_back(constraint.getProposition());
  return ParamOperatorAttr::get(POC::And, operands);
}

bool LIT::isPropositionPrecluded(TypedAttr proposition, TypedAttr assumptions) {
  TypedAttr negated = ParamOperatorAttr::getNot(proposition);
  return isPropositionImplied(negated, assumptions).isTrue();
}

/// Recover a boolean conditional even when the scalar proposition is extracted
/// from a conditional returning the builtin `Bool` struct.
std::optional<BooleanConditional> LIT::getBooleanConditional(TypedAttr value) {
  StructExtractAttr extract;
  TypedAttr inner = getCanonicalAttr(value);
  if ((extract = dyn_cast<StructExtractAttr>(inner)))
    inner = extract.getStructValue();

  auto op = dyn_cast<ParamOperatorAttr>(inner);
  if (!op || op.getOpcode() != POC::Cond)
    return std::nullopt;

  ArrayRef<TypedAttr> operands = op.getOperands();
  assert(operands.size() == 3 && "cond should have 3 operands");
  auto [condition, thenValue, elseValue] =
      BooleanConditional{operands[0], operands[1], operands[2]};
  if (extract) {
    thenValue = StructExtractAttr::get(thenValue, extract.getField(),
                                       extract.getType());
    elseValue = StructExtractAttr::get(elseValue, extract.getField(),
                                       extract.getType());
  }
  return BooleanConditional{condition, thenValue, elseValue};
}

/// Rewrite cond(a, b, a) patterns to and(a, b) for constraint propositions.
/// This handles patterns from "and"/"or" operators to make constraints
/// decomposable:
///   cond(a, b, a) -> and(a, b)  // from "a and b"
///   cond(a, a, b) -> or(a, b)   // from "a or b"
/// Also distributes struct field extraction through cond operations:
///   struct.extract(cond(a, b, c), field) ->
///     and/or(struct.extract(b, field), struct.extract(c, field))
/// Recursively processes nested cond operations to handle "a and b and c", and
/// conds under logical operators to handle "not (a and b)".
TypedAttr LIT::deShortCircuitCond(TypedAttr value) {
  assert(isScalarOf<KGENDType::kBool>(value.getType()) &&
         "expected scalar<bool>");

  auto cond = getBooleanConditional(value);
  if (!cond) {
    auto op = dyn_cast<ParamOperatorAttr>(getCanonicalAttr(value));
    if (!op || (op.getOpcode() != POC::And && op.getOpcode() != POC::Or &&
                op.getOpcode() != POC::Xor))
      return value;
    bool changed = false;
    SmallVector<TypedAttr> operands;
    for (TypedAttr operand : op.getOperands()) {
      TypedAttr rewritten = operand;
      if (isScalarOf<KGENDType::kBool>(operand.getType()))
        rewritten = deShortCircuitCond(operand);
      changed |= rewritten != operand;
      operands.push_back(rewritten);
    }
    if (!changed)
      return value;
    return SugarAttr::getPreserved(
        value, ParamOperatorAttr::get(op.getOpcode(), operands));
  }
  auto [condOrig, trueVal, falseVal] = *cond;

  POC opcode;
  if (condOrig == falseVal) {
    opcode = POC::And;
  } else if (condOrig == trueVal) {
    opcode = POC::Or;
  } else {
    // Not a pattern we recognize. Return unchanged.
    return value;
  }

  // Recursively rewrite nested conds in all operands.
  trueVal = deShortCircuitCond(trueVal);
  falseVal = deShortCircuitCond(falseVal);

  TypedAttr logicalOp = ParamOperatorAttr::get(opcode, {trueVal, falseVal});
  // Use Preserved sugar to indicate this is an internal transformation for
  // preserving nested sugar.
  return SugarAttr::getPreserved(value, logicalOp);
}

ConstraintAttr LIT::buildBranchAssumption(TypedAttr cond, bool invertCondition,
                                          Location loc) {
  // Convert `x and y` to `x & y` so we get better canonicalization.
  TypedAttr branchCondition = deShortCircuitCond(cond);
  if (invertCondition)
    branchCondition = ParamOperatorAttr::getNot(branchCondition);
  return ConstraintAttr::get(branchCondition, loc, /*message=*/StringAttr());
}

void LIT::appendComptimeBranchAssumptions(
    Block *block, Operation *stopAt, SmallVectorImpl<ConstraintAttr> &result) {
  for (Region *region = block->getParent(); region;) {
    Operation *parent = region->getParentOp();
    if (!parent || parent == stopAt)
      return;
    // Elaboration keeps only the selected arm, so its body may assume that the
    // arm was selected.
    if (auto ifOp = dyn_cast<HLCF::ComptimeIfOp>(parent)) {
      ArrayRef<Attribute> conds = ifOp.getCondAttrs();
      unsigned arm = region->getRegionNumber();
      unsigned numPrior = std::min<unsigned>(arm, conds.size());
      for (Attribute cond : conds.take_front(numPrior))
        result.push_back(buildBranchAssumption(
            cast<TypedAttr>(cond), /*invertCondition=*/true, ifOp.getLoc()));
      if (arm < conds.size())
        result.push_back(buildBranchAssumption(cast<TypedAttr>(conds[arm]),
                                               /*invertCondition=*/false,
                                               ifOp.getLoc()));
    }
    region = parent->getParentRegion();
  }
}

/// Read short-circuit `and`/`or` conditionals in `prop` as logical operators,
/// which is sound for implication even though evaluation must short-circuit.
static TypedAttr getImplicationForm(TypedAttr prop) {
  if (!isScalarOf<KGENDType::kBool>(prop.getType()))
    return getCanonicalAttr(prop);
  return getCanonicalAttr(deShortCircuitCond(prop));
}

TriBool LIT::isPropositionImplied(TypedAttr proposition, TypedAttr assumption) {
  assert(assumption && "an assumption set is never null");
  switch (testClause(getImplicationForm(assumption),
                     getImplicationForm(proposition))) {
  case ClauseInsertResult::Redundant:
    return TriBool::yes();
  case ClauseInsertResult::Contradiction:
    return TriBool::no();
  case ClauseInsertResult::Added:
    return TriBool::unknown();
  }
  llvm_unreachable("unhandled ClauseInsertResult");
}

void LIT::forEachConformsToInProposition(
    TypedAttr proposition,
    llvm::function_ref<void(TypeConformsToTraitAttr)> callback) {
  proposition = getCanonicalAttr(proposition);

  auto visit = [&](TypedAttr attr) {
    if (auto ct = dyn_cast<TypeConformsToTraitAttr>(getCanonicalAttr(attr)))
      callback(ct);
  };

  // Canonical AND is flattened to a single n-ary node, so iterate its
  // operands directly. Otherwise treat the proposition itself as a single
  // candidate.
  if (auto op = sugarDynCast<ParamOperatorAttr>(proposition);
      op && op.getOpcode() == POC::And) {
    for (TypedAttr operand : op.getOperands())
      visit(operand);
    return;
  }
  visit(proposition);
}

TraitType LIT::getTraitBoundFromAssumptions(
    TypedAttr typeAttr, TypedAttr assumptions,
    llvm::function_ref<TraitDeclOp(SymbolRefAttr)> traitDeclResolver) {
  typeAttr = getCanonicalAttr(typeAttr);

  if (isTriviallyTrueProposition(assumptions))
    return {};

  TypedAttr targetStripped = stripIdentityWrappers(typeAttr);

  auto targetParamListGet = dyn_cast<ParamListGetAttr>(targetStripped);
  TypedAttr targetParamList;
  if (targetParamListGet)
    targetParamList = stripIdentityWrappers(
        getCanonicalAttr(targetParamListGet.getParamList()));

  // Collect trait symbols from all relevant conforms_to constraints.
  SmallVector<TraitSymbolAttr> allTraits;
  forEachConformsToInProposition(assumptions, [&](TypeConformsToTraitAttr ct) {
    TypedAttr striped =
        stripIdentityWrappers(getCanonicalAttr(ct.getTypeValue()));
    if (isEqualCanon(striped, targetStripped) ||
        (targetParamList && isEqualCanon(striped, targetParamList))) {
      std::optional<ArrayRef<TraitSymbolAttr>> symOr = ct.getTraitSymbols();
      if (!symOr)
        return;
      allTraits.append(symOr->begin(), symOr->end());
    }
  });

  if (allTraits.empty())
    return {};

  // Canonicalize to include ancestor traits.
  sortAndDeduplicateTraitSymbols(allTraits);

  return TraitType::get(typeAttr.getContext(), allTraits);
}

ParamDeclRefAttr LIT::extractParamDeclRef(TypedAttr attr) {
  if (auto upcast = dyn_cast<UpcastAttr>(attr))
    return extractParamDeclRef(upcast.getInputTypeValue());

  if (auto typeParam = dyn_cast<TypeParamAttr>(attr)) {
    Type innerType = typeParam.getTypeValue();
    if (auto innerParamType = dyn_cast<ParamType>(innerType))
      return extractParamDeclRef(innerParamType.getParam());
  }

  if (auto paramRef = dyn_cast<ParamDeclRefAttr>(attr))
    return paramRef;

  return {};
}
