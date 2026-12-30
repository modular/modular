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
// This file implements the KGEN dialect operations.
//
//===----------------------------------------------------------------------===//

#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/HLCFDialect/HLCFUtils.h"
#include "Mojo/KGENDialect/KGENAttrs.h"
#include "Mojo/KGENDialect/KGENParameters.h"
#include "Mojo/KGENDialect/KGENTypes.h"
#include "Mojo/KGENDialect/KGENUtils.h"
#include "Mojo/KGENDialect/ParameterEvaluator.h"
#include "Support/Compiler/OperationUtils.h"
#include "Support/DebugInfoDialect/IR/DebugInfoAttrs.h"
#include "Support/MDialect/ParserUtils.h"
#include "Support/STLExtras.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/FunctionImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/DebugStringHelper.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace M;
using namespace KGEN;

//===----------------------------------------------------------------------===//
// ParamConstantOp
//===----------------------------------------------------------------------===//

static ParseResult parseParamConstantOpValue(OpAsmParser &p, TypedAttr &value,
                                             Type &resultType) {
  if (parseColonTypeOrIndex(p, resultType) || p.parseEqual() || p.parseLess() ||
      parseParamValue(p, value, resultType) || p.parseGreater())
    return failure();
  return success();
}

static void printParamConstantOpValue(OpAsmPrinter &p, Operation *,
                                      TypedAttr value, Type resultType) {
  printColonTypeOrIndex(p, value.getType());
  p << " = <";
  printParamValue(p, value);
  p << ">";
}

/// Parameter materialization operations are not allowed to materialize
/// capturing signature-typed values, since they can be inlined.
template <typename OpT>
static LogicalResult verifyParamValueOp(OpT op) {
  if (op.getValue().getType() == op.getType())
    return success();
  return op.emitOpError() << "parameter type " << op.getValue().getType()
                          << " does not match result type " << op.getType();
}

/// Return true if the parameter value contains function symbols, making the
/// operation implicit parametric.
static bool containsFuncSymbols(TypedAttr value) {
  mlir::AttrTypeWalker walker;
  walker.addWalk([](FuncSymbolAttr) { return WalkResult::interrupt(); });
  return walker.walk(value).wasInterrupted();
}

LogicalResult ParamConstantOp::verify() { return verifyParamValueOp(*this); }

void ParamConstantOp::getAsmResultNames(
    function_ref<void(Value, StringRef)> setNameFn) {
  // If the type of the value has a registered pretty name, use that for the SSA
  // value name.
  if (std::optional<StringRef> name =
          getContext()->getLoadedDialect<KGENDialect>()->getTypeName(
              getType().getTypeID())) {
    setNameFn(getResult(), *name);
    return;
  }

  // Otherwise, handle some common cases here.
  if (isa<IndexType>(getType())) {
    if (auto intVal = dyn_cast<IntegerAttr>(getValue()))
      setNameFn(getResult(), ("index" + Twine(intVal.getInt())).str());
    else
      setNameFn(getResult(), "index");
  }
}

bool ParamConstantOp::isImplicitlyParametric() {
  return containsFuncSymbols(getValue());
}

void ParamConstantOp::walkDefinitions(
    function_ref<void(ParamDeclAttr, const ParamDefValue &)> walkDef) {}

//===----------------------------------------------------------------------===//
// ParamMaterializeOp
//===----------------------------------------------------------------------===//

LogicalResult ParamMaterializeOp::verify() { return verifyParamValueOp(*this); }

bool ParamMaterializeOp::isImplicitlyParametric() {
  return containsFuncSymbols(getValue());
}

void ParamMaterializeOp::walkDefinitions(
    function_ref<void(ParamDeclAttr, const ParamDefValue &)> walkDef) {}

//===----------------------------------------------------------------------===//
// ParamDeclareOp
//===----------------------------------------------------------------------===//

static ParseResult parseParamDeclareOpValue(OpAsmParser &p,
                                            ParamDeclAttr &paramDecl,
                                            TypedAttr &value) {
  if (parseParamDecl(p, paramDecl) || p.parseEqual() || p.parseLess() ||
      parseParamValue(p, value, paramDecl.getType()) || p.parseGreater())
    return failure();

  return success();
}

static void printParamDeclareOpValue(OpAsmPrinter &p, Operation *,
                                     ParamDeclAttr paramDecl, TypedAttr value) {
  printParamDecl(p, paramDecl);
  p << " = <";
  printParamValue(p, value);
  p << ">";
}

void ParamDeclareOp::walkDefinitions(
    function_ref<void(ParamDeclAttr, const ParamDefValue &)> walkDef) {
  walkDef(getParamDecl(), getValue());
}

/// Verify that the type of the declaration matches the type of the attribute.
LogicalResult ParamDeclareOp::verify() {
  if (getParamDecl().getType() == getValue().getType())
    return success();
  return emitOpError("declares a parameter with type ")
         << getParamDecl().getType() << " but parameter expression has type "
         << getValue().getType();
}

//===----------------------------------------------------------------------===//
// ParamApplyOp
//===----------------------------------------------------------------------===//

static ParseResult parseParamApplyOp(AsmParser &p, ParamDeclAttr &paramDecl,
                                     TypedAttr &callee,
                                     ParameterExprArrayAttr &operands) {
  StringAttr paramName;
  FuncTypeGeneratorType calleeType;
  SmallVector<TypedAttr> operandValues;
  llvm::SMLoc sigLoc;
  if (parseParamName(p, paramName) || p.parseEqual() || p.parseLSquare() ||
      parseKGENType(p, calleeType) || p.parseColon() ||
      p.getCurrentLocation(&sigLoc) || parseParamValue(p, callee, calleeType) ||
      p.parseRSquare() || p.parseLParen() ||
      failableInterleave(
          calleeType.getBody().getArguments(),
          [&](Type type) {
            return parseParamValue(p, operandValues.emplace_back(), type);
          },
          [&] { return p.parseComma(); }) ||
      p.parseRParen())
    return failure();
  if (calleeType.getBody().getNumResults() != 1)
    return p.emitError(sigLoc, "expected callee to have 1 result");
  paramDecl =
      ParamDeclAttr::get(paramName, calleeType.getBody().getResults().front());
  operands = ParameterExprArrayAttr::get(p.getContext(), operandValues);
  return success();
}

static void printParamApplyOp(AsmPrinter &p, Operation *op,
                              ParamDeclAttr paramDecl, TypedAttr callee,
                              ParameterExprArrayAttr operands) {
  printParamName(p, paramDecl.getName());
  p << " = [";
  printKGENType(p, callee.getType());
  p << ": ";
  printParamValue(p, callee);
  p << "](";
  llvm::interleaveComma(operands, p,
                        [&](TypedAttr value) { printParamValue(p, value); });
  p << ')';
}

LogicalResult ParamApplyOp::verify() {
  auto type = cast<FuncTypeGeneratorType>(getCallee().getType());
  if (type.getInputParamTypes().empty())
    return success();
  return emitOpError("callee signature must be concrete");
}

void ParamApplyOp::walkDefinitions(
    function_ref<void(ParamDeclAttr, const ParamDefValue &)> walkDef) {
  ParamDefValue def;
  def.exprs.push_back(getCallee());
  llvm::append_range(def.exprs, getOperands());
  walkDef(getParamDecl(), def);
}

void ParamApplyOp::walkDeclarations(
    function_ref<void(ParamDeclAttr)> walkDecl) {
  walkDecl(getParamDecl());
}

void ParamApplyOp::renameDeclarations(ArrayRef<ParamDeclAttr> decls) {
  assert(decls.size() == 1);
  setParamDeclAttr(decls.front());
}

//===----------------------------------------------------------------------===//
// ParamAssertOp
//===----------------------------------------------------------------------===//

/// This operation defines no parameters.
void ParamAssertOp::walkDefinitions(
    function_ref<void(ParamDeclAttr, const ParamDefValue &)> walkDef) {}

/// This operation is implicitly parametric.
bool ParamAssertOp::isImplicitlyParametric() { return true; }

//===----------------------------------------------------------------------===//
// WitnessOp
//===----------------------------------------------------------------------===//

/// Parses an optional `public`, `private` or `nested` keyword, as `func.func`
/// spells symbol visibility.
static ParseResult parseSymVisibility(AsmParser &p, StringAttr &visibility) {
  StringRef keyword;
  if (succeeded(
          p.parseOptionalKeyword(&keyword, {"public", "private", "nested"})))
    visibility = p.getBuilder().getStringAttr(keyword);
  return success();
}

static void printSymVisibility(AsmPrinter &p, Operation *,
                               StringAttr visibility) {
  if (visibility)
    p << visibility.getValue() << ' ';
}

/// Parses the optional `<fnAttrs = {...}, fnArgAttrs = [...]>` clause that
/// closes a function signature. Both are properties, so without this they
/// would print after the body, where `prop-dict` puts them.
template <typename FnAttrsT, typename FnArgAttrsT>
static ParseResult parseFnAttrClause(OpAsmParser &p, FnAttrsT &fnAttrs,
                                     FnArgAttrsT &fnArgAttrs) {
  if (p.parseOptionalLess())
    return success();
  do {
    StringRef keyword;
    llvm::SMLoc loc = p.getCurrentLocation();
    if (p.parseKeyword(&keyword) || p.parseEqual())
      return failure();
    if (keyword == "fnAttrs") {
      if (p.parseAttribute(fnAttrs))
        return failure();
    } else if (keyword == "fnArgAttrs") {
      if (p.parseAttribute(fnArgAttrs))
        return failure();
    } else {
      return p.emitError(loc, "expected 'fnAttrs' or 'fnArgAttrs'");
    }
  } while (succeeded(p.parseOptionalComma()));
  return p.parseGreater();
}

/// Prints the clause `parseFnAttrClause` reads, and nothing when both are at
/// their defaults.
template <typename FnAttrsT, typename FnArgAttrsT>
static void printFnAttrClause(OpAsmPrinter &p, FnAttrsT fnAttrs,
                              FnArgAttrsT fnArgAttrs) {
  bool hasFnAttrs = fnAttrs && !fnAttrs.empty();
  bool hasArgAttrs = fnArgAttrs && !fnArgAttrs.empty();
  if (!hasFnAttrs && !hasArgAttrs)
    return;
  p << " <";
  if (hasFnAttrs) {
    p << "fnAttrs = ";
    p.printAttribute(fnAttrs);
  }
  if (hasArgAttrs) {
    if (hasFnAttrs)
      p << ", ";
    p << "fnArgAttrs = ";
    p.printAttribute(fnArgAttrs);
  }
  p << '>';
}

//===----------------------------------------------------------------------===//
// GeneratorOp
//===----------------------------------------------------------------------===//

static ParseResult
parseGeneratorOp(OpAsmParser &p, ExportKindAttr &exportKind,
                 StringAttr &symName, TypeAttr &signatureAttr,
                 TypeAttr &functionTypeAttr, ParamDeclArrayAttr &inputParams,
                 Attribute &inlineLevel, DecoratorsAttr &decorators,
                 ArrayAttr &fnAttrs, ArrayAttr &fnArgAttrs, Region &body) {
  if (parseSymbolExport(p, exportKind) || p.parseSymbolName(symName))
    return failure();

  SmallVector<OpAsmParser::Argument> args;
  FuncTypeGeneratorType signature;
  FunctionType functionType;
  ParamDeclArrayAttr resultParams;
  if (parseFunctionFuncTypeGenerator(p, args, inputParams, resultParams,
                                     functionType, signature))
    return failure();
  if (!resultParams.empty())
    return p.emitError(p.getCurrentLocation(), "invalid result parameters");

  signatureAttr = TypeAttr::get(signature);
  functionTypeAttr = TypeAttr::get(functionType);

  if (parseOptionalInline(p, inlineLevel) ||
      parseOptionalDecorators(p, decorators))
    return failure();

  // The printer spells out a signature the printed types cannot rebuild.
  if (succeeded(p.parseOptionalKeyword("signature"))) {
    FuncTypeGeneratorType explicitSignature;
    if (p.parseType(explicitSignature))
      return failure();
    signatureAttr = TypeAttr::get(explicitSignature);
  }

  if (parseFnAttrClause(p, fnAttrs, fnArgAttrs) ||
      p.parseRegion(body, args, /*enableNameShadowing=*/true))
    return failure();
  return success();
}

static void printGeneratorOp(OpAsmPrinter &p, Operation *op,
                             ExportKindAttr exportKind, StringAttr symName,
                             TypeAttr signature, TypeAttr functionType,
                             ParamDeclArrayAttr inputParams,
                             Attribute inlineLevel, DecoratorsAttr decorators,
                             ArrayAttr fnAttrs, ArrayAttr fnArgAttrs,
                             Region &body) {
  printSymbolExport(p, op, exportKind);
  p << ' ';
  p.printSymbolName(symName);
  printFunctionFuncTypeGenerator(
      p, &body, inputParams, /*resultParams=*/{},
      cast<FunctionType>(functionType.getValue()),
      cast<FuncTypeGeneratorType>(signature.getValue()));
  printOptionalInline(p, inlineLevel);
  printOptionalDecorators(p, op, decorators);

  // The parser rebuilds `funcTypeGenerator` from the printed body-view types,
  // which only works when they reference nothing but the input parameters. A
  // signature that names a parameter the body lifts, for example, has to be
  // printed as well.
  auto signatureType = cast<FuncTypeGeneratorType>(signature.getValue());
  FuncType signatureBody = signatureType.getBody();
  if (FuncTypeGeneratorType::remapToFuncTypeGenerator(
          inputParams.getValue(), cast<FunctionType>(functionType.getValue()),
          signatureBody.getArgConventions(),
          signatureBody.getFnEffects()) != signatureType) {
    p << " signature ";
    p.printType(signatureType);
  }
  printFnAttrClause(p, fnAttrs, fnArgAttrs);

  p << ' ';
  p.printRegion(body, /*printEntryBlockArgs=*/false);
}

LogicalResult GeneratorOp::verify() {
  if (failed(verifyInlineLevel(*this, getInlineLevelAttr())))
    return failure();

  if (ArrayAttr argsArray = getFnArgAttrs();
      !argsArray.empty() && argsArray.size() != getNumArguments())
    return emitOpError("FnArgAttrArray size does not equal number of "
                       "arguments, got ")
           << argsArray.size();

  // The `funcTypeGenerator` must be self-contained: a by-name
  // `ParamDeclRefAttr` only resolves against this op's `inputParams`, so it
  // must not appear. `SugarAttr` subtrees are skipped: a `SugarAttr` retains
  // the original sugared form of an alias, which embeds a `ParamDeclRefAttr`
  // purely as a display label (paired with the resolved value), not as a real
  // reference. The walk must be pre-order so the skip prunes the subtree before
  // its refs are visited.
  ParamDeclRefAttr byNameRef;
  mlir::AttrTypeWalker walker;
  walker.addWalk([](SugarAttr) { return WalkResult::skip(); });
  walker.addWalk([&](ParamDeclRefAttr ref) {
    byNameRef = ref;
    return WalkResult::interrupt();
  });
  walker.walk<mlir::WalkOrder::PreOrder>(getFuncTypeGenerator());
  if (byNameRef)
    return emitOpError("funcTypeGenerator is not self-contained: it references "
                       "parameter '")
           << byNameRef.getName().getValue() << "' by name instead of by index";

  return success();
}

//===----------------------------------------------------------------------===//
// FuncOp
//===----------------------------------------------------------------------===//

static ParseResult parseFuncOp(OpAsmParser &p, ExportKindAttr &exportKind,
                               StringAttr &name, TypeAttr &signature,
                               Attribute &inlineLevel,
                               DecoratorsAttr &decorators,
                               DictionaryAttr &fnAttrs, ArrayAttr &fnArgAttrs,
                               Region &body) {
  if (parseSymbolExport(p, exportKind) || p.parseSymbolName(name))
    return failure();

  SmallVector<OpAsmParser::Argument> args;
  FunctionType functionType;
  SmallVector<ArgConvention> conventions;
  FnEffects effects;
  auto parseArg = [&](SmallVectorImpl<Type> &argTypes) -> ParseResult {
    OpAsmParser::Argument &arg = args.emplace_back();
    if (p.parseArgument(arg, /*allowType=*/true) ||
        parseArgConvention(p, conventions.emplace_back()))
      return failure();
    argTypes.push_back(arg.type);
    return success();
  };
  llvm::SMLoc loc = p.getCurrentLocation();
  if (parseSignatureValues(p, parseArg, functionType, effects,
                           /*optionalResultList=*/true))
    return failure();
  auto sig = FuncType::getChecked([&] { return p.emitError(loc); },
                                  functionType, conventions, effects);
  if (!sig)
    return failure();
  signature = TypeAttr::get(GeneratorType::get(/*inputParamTypes=*/{}, sig));

  if (parseOptionalInline(p, inlineLevel) ||
      parseOptionalDecorators(p, decorators) ||
      parseFnAttrClause(p, fnAttrs, fnArgAttrs) ||
      p.parseRegion(body, args, /*enableNameShadowing=*/true))
    return failure();
  return success();
}

static void printFuncOp(OpAsmPrinter &p, Operation *op,
                        ExportKindAttr exportKind, StringAttr name,
                        TypeAttr signature, Attribute inlineLevel,
                        DecoratorsAttr decorators, DictionaryAttr fnAttrs,
                        ArrayAttr fnArgAttrs, Region &body) {
  FuncType sig = cast<FuncTypeGeneratorType>(signature.getValue()).getBody();

  printSymbolExport(p, op, exportKind);
  p << ' ';
  p.printSymbolName(name);
  auto printArg = [&](unsigned i) {
    p.printRegionArgument(body.getArgument(i));
    printArgConvention(p, sig.getArgConvention(i));
  };
  printSignatureValues(p, printArg, sig.getValues(), sig.getArgConventions(),
                       sig.getFnEffects(),
                       /*optionalResultList=*/true);
  printOptionalInline(p, inlineLevel);
  printOptionalDecorators(p, op, decorators);
  printFnAttrClause(p, fnAttrs, fnArgAttrs);

  p << ' ';
  p.printRegion(body, /*printEntryBlockArgs=*/false);
}

LogicalResult FuncOp::verify() {
  if (failed(verifyInlineLevel(*this, getInlineLevelAttr())))
    return failure();

  // External declarations have no body to check.
  if (getBodyRegion().empty())
    return success();
  FunctionType type = getFunctionType();
  if (type.getNumInputs() != getNumArguments()) {
    return mlir::emitError(getLoc(), "'kgen.func' op function type expected ")
           << type.getNumInputs() << " arguments but region has "
           << getNumArguments();
  }
  for (auto [i, arg, type] :
       llvm::enumerate(getArguments(), type.getInputs())) {
    if (arg.getType() != type) {
      return mlir::emitError(arg.getLoc(), "'kgen.func' op argument #")
             << i << " type is " << arg.getType()
             << " but function type expected " << type;
    }
  }
  if (ArrayAttr fnArgAttrs = getFnArgAttrs();
      !fnArgAttrs.empty() && fnArgAttrs.size() != getNumArguments()) {
    return emitOpError("fnArgAttrs size does not equal number of "
                       "arguments, got ")
           << fnArgAttrs.size();
  }
  return success();
}

//===----------------------------------------------------------------------===//
// ExternGeneratorOp
//===----------------------------------------------------------------------===//

TypedAttr ExternGeneratorOp::getInlineLevel() {
  return KGEN::getInlineLevelAttr(getContext(), InlineLevel::Never);
}

static ParseResult parseExternGenerator(OpAsmParser &p, TypeAttr &signature,
                                        TypeAttr &functionType,
                                        ParamDeclArrayAttr &inputParams) {
  SmallVector<OpAsmParser::Argument> args;
  FunctionType funcType;
  FuncTypeGeneratorType sigType;
  ParamDeclArrayAttr resultParams;
  if (parseFunctionFuncTypeGenerator(p, args, inputParams, resultParams,
                                     funcType, sigType))
    return failure();
  if (!resultParams.empty())
    return p.emitError(p.getCurrentLocation(), "invalid result parameters");
  functionType = TypeAttr::get(funcType);
  signature = TypeAttr::get(sigType);
  return success();
}

static void printExternGenerator(OpAsmPrinter &p, Operation *op,
                                 TypeAttr signature, TypeAttr functionType,
                                 ParamDeclArrayAttr inputParams) {
  printFunctionFuncTypeGenerator(
      p, /*region=*/nullptr, inputParams,
      /*resultParams=*/{}, cast<FunctionType>(functionType.getValue()),
      cast<FuncTypeGeneratorType>(signature.getValue()));
}

//===----------------------------------------------------------------------===//
// StructGeneratorOp
//===----------------------------------------------------------------------===//

static ParseResult parseStructGeneratorSpec(OpAsmParser &p,
                                            ParamDeclArrayAttr &inputParams,
                                            TypeAttr &valueDomainTypeAttr,
                                            TypeAttr &metaTypeAttr,
                                            Region &body) {
  SmallVector<ParamDeclAttr> paramAttrs;
  if (succeeded(p.parseOptionalLess()) &&
      (parseParamDeclAttrs(p, paramAttrs) || p.parseGreater()))
    return failure();
  inputParams = ParamDeclArrayAttr::get(p.getContext(), paramAttrs);

  // Derive generator type input params.
  SmallVector<Type> inputParamTypes(llvm::map_range(
      paramAttrs, [](ParamDeclAttr decl) { return decl.getType(); }));

  Type metaType;
  Type valueDomainType;
  if (parseColonTypeOrDefault(p, metaType, TypeType::get(p.getContext())) ||
      p.parseEqual() || parseKGENType(p, valueDomainType))
    return failure();
  valueDomainTypeAttr = TypeAttr::get(valueDomainType);
  metaTypeAttr = TypeAttr::get(metaType);

  auto bodyResult = p.parseOptionalRegion(body);
  if (bodyResult.has_value() && failed(*bodyResult))
    return failure();
  if (body.empty())
    body.emplaceBlock();
  return success();
}

static void printStructGeneratorSpec(OpAsmPrinter &p, Operation *op,
                                     ParamDeclArrayAttr inputParams,
                                     TypeAttr valueDomainTypeAttr,
                                     TypeAttr metaTypeAttr, Region &body) {
  if (inputParams && !inputParams.empty()) {
    p << '<';
    printParamDeclAttrs(p, inputParams);
    p << '>';
  }

  printColonTypeOrDefault(p, metaTypeAttr.getValue(),
                          TypeType::get(op->getContext()));
  p << " = ";
  printKGENType(p, valueDomainTypeAttr.getValue());

  if (!body.empty() && !body.front().empty())
    p.printRegion(body);
}

/// StructGeneratorOps are not exported for now.
ExportKind StructGeneratorOp::getExportKind() {
  return ExportKind::NotExported;
}
void StructGeneratorOp::setExportKind(ExportKind kind) {
  assert(kind == ExportKind::NotExported &&
         "StructGeneratorOp is not exported");
}

std::optional<size_t> StructGeneratorOp::findFieldIndex(StringRef name) {
  auto structType = cast<StructInstanceType>(getValueDomainType());
  size_t index = 0;
  for (StructDefFieldAttr field : structType.getFields()) {
    if (field.getName().getValue() == name)
      return index;
    ++index;
  }
  return std::nullopt;
}

TypedAttr StructGeneratorOp::getFieldType(StringRef name, Type metaType) {
  auto structType = cast<StructInstanceType>(getValueDomainType());
  for (StructDefFieldAttr field : structType.getFields())
    if (field.getName().getValue() == name)
      return field.getTypeValue();
  return nullptr;
}

void StructGeneratorOp::getFieldNames(SmallVectorImpl<StringAttr> &names) {
  auto structType = cast<StructInstanceType>(getValueDomainType());
  for (StructDefFieldAttr field : structType.getFields())
    names.push_back(field.getName());
}

void StructGeneratorOp::getFieldTypes(SmallVectorImpl<TypedAttr> &types,
                                      Type metaType) {
  auto structType = cast<StructInstanceType>(getValueDomainType());
  for (StructDefFieldAttr field : structType.getFields()) {
    // Convert from !kgen.type to (eg) AnyType.
    types.push_back(
        ParamOperatorAttr::getRebind(field.getTypeValue(), metaType));
  }
}

FailureOr<ArrayAttr>
StructGeneratorOp::getAnnotations(std::optional<int> fieldIdx) {
  if (!fieldIdx.has_value())
    return getAnnotationsAttr();

  auto structType = cast<StructInstanceType>(getValueDomainType());
  if (fieldIdx < structType.getFields().size())
    return structType.getFields()[*fieldIdx].getAnnotations();
  return failure();
}

/// Use declaration order for the index, but read the unbound expression from
/// the sparse generator metadata. A missing entry is not an invalid index.
FailureOr<TypedAttr> StructGeneratorOp::getFieldDefault(size_t index) {
  auto fields = cast<StructInstanceType>(getValueDomainType()).getFields();
  if (index >= fields.size())
    return failure();
  DictionaryAttr defaults = getFieldDefaultsAttr();
  return defaults ? defaults.getAs<TypedAttr>(fields[index].getName())
                  : TypedAttr();
}

//===----------------------------------------------------------------------===//
// StructInstanceOp
//===----------------------------------------------------------------------===//

static ParseResult parseStructInstanceSpec(OpAsmParser &p,
                                           TypeAttr &valueDomainTypeAttr,
                                           TypeAttr &metaTypeAttr,
                                           Region &body) {
  ParamDeclArrayAttr params;
  mlir::SMLoc startLoc = p.getCurrentLocation();
  if (failed(parseStructGeneratorSpec(p, params, valueDomainTypeAttr,
                                      metaTypeAttr, body)))
    return failure();
  if (!params.empty())
    return p.emitError(startLoc, "struct.instance cannot be parameterized");
  return success();
}

static void printStructInstanceSpec(OpAsmPrinter &p, Operation *op,
                                    TypeAttr valueDomainTypeAttr,
                                    TypeAttr metaTypeAttr, Region &body) {
  printStructGeneratorSpec(p, op, {}, valueDomainTypeAttr, metaTypeAttr, body);
}

//===----------------------------------------------------------------------===//
// CallOp
//===----------------------------------------------------------------------===//

static ParseResult
parseCallOp(OpAsmParser &p, TypedAttr &calleeAttr,
            SmallVectorImpl<OpAsmParser::UnresolvedOperand> &operands,
            SmallVectorImpl<Type> &operandTypes,
            SmallVectorImpl<Type> &resultTypes) {
  SymbolRefAttr callee;
  ParameterExprArrayAttr paramValues;
  if (p.parseAttribute(callee) || parseParameterValues(p, paramValues) ||
      p.parseOperandList(operands, AsmParser::Delimiter::Paren) ||
      p.parseColon())
    return failure();

  FuncTypeGeneratorType signature;
  FunctionType functionType;
  if (parseKGENFuncTypeGenerator(p, functionType, signature))
    return failure();
  calleeAttr = FuncSymbolGenerator::get(
      {},
      FuncSymbolAttr::get(callee, signature.getInstantiatedBody(),
                          paramValues.getValue()),
      signature.getParamListAttrs());
  llvm::append_range(operandTypes, functionType.getInputs());
  llvm::append_range(resultTypes, functionType.getResults());
  return success();
}

static void printCallOp(OpAsmPrinter &p, Operation *op, TypedAttr calleeAttr,
                        ValueRange operands, TypeRange operandTypes,
                        TypeRange resultTypes) {
  FuncSymbolGenerator callee(calleeAttr);
  p << callee.getSymbol();
  printParameterValues(p, callee.getParamValues());
  p << '(';
  p.printOperands(operands);
  p << ") : ";
  printSignatureValues(
      p, FunctionType::get(op->getContext(), operandTypes, resultTypes),
      callee.getType());
}

void CallOp::concretizeCallee(IRRewriter &b, FuncSymbolGenerator callee) {
  setCalleeAttr(callee);
}

FailureOr<InlineResult> CallOp::prepInline(mlir::RewriterBase &b) {
  StringAttr label = b.getStringAttr("inlined_cf_scope");
  auto op =
      HLCF::LoopOp::create(b, getLoc(), getResultTypes(), ValueRange(), label);
  return {{op, [label, &b](Operation *op) {
             b.replaceOpWithNewOp<HLCF::BreakOp>(op, op->getOperands(), label);
           }}};
}

static LogicalResult verifyCallOp(Operation *op, ValueRange args,
                                  FuncType signature) {
  if (failed(verifyCallOperands(op, args, signature)) ||
      failed(verifyCallResults(op, op->getResults(), signature)))
    return failure();
  return success();
}

LogicalResult CallOp::verify() {
  if (!FuncSymbolGenerator::dynCast(getCallee()))
    return emitOpError("expected callee to be a function symbol generator");
  return verifyCallOp(*this, getOperands(), getCalleeType().getBody());
}

//===----------------------------------------------------------------------===//
// CallIndirectOp
//===----------------------------------------------------------------------===//

LogicalResult CallIndirectOp::verify() {
  return verifyCallOp(*this, getArguments(), getCallee().getType().getBody());
}

//===----------------------------------------------------------------------===//
// CallParamOp
//===----------------------------------------------------------------------===//

void CallParamOp::concretizeCallee(IRRewriter &b, FuncSymbolGenerator callee) {
  b.replaceOpWithNewOp<CallOp>(*this, getResultTypes(), callee, getOperands());
}

FailureOr<InlineResult> CallParamOp::prepInline(mlir::RewriterBase &b) {
  // Inlining not supported for this op
  return failure();
}

LogicalResult CallParamOp::verify() {
  return verifyCallOp(*this, getOperands(), getCalleeType().getBody());
}
//===----------------------------------------------------------------------===//
// CreateFuncPtrOp
//===----------------------------------------------------------------------===//

LogicalResult
CreateFuncPtrOp::inferReturnTypes(MLIRContext *ctx, std::optional<Location> loc,
                                  Adaptor adaptor,
                                  SmallVectorImpl<Type> &results) {
  auto callee = dyn_cast_or_null<TypedAttr>(adaptor.getCalleeAttr());
  if (!callee) {
    return mlir::emitOptionalError(
        loc, "'create_func_ptr' expected TypedAttr 'callee'");
  }
  auto sigGen = dyn_cast<FuncTypeGeneratorType>(callee.getType());
  if (!sigGen) {
    return mlir::emitOptionalError(
        loc,
        "'create_func_ptr' attribute 'callee' must have FuncTypeGeneratorType");
  }
  results.push_back(sigGen);
  return mlir::success();
}

FailureOr<InlineResult> CreateFuncPtrOp::prepInline(mlir::RewriterBase &b) {
  // Materializing a function pointer is not a call and cannot be inlined.
  return failure();
}

//===----------------------------------------------------------------------===//
// CreateRegStubOp
//===----------------------------------------------------------------------===//

LogicalResult CreateRegStubOp::verify() {
  FuncType calleeSig =
      cast<FuncTypeGeneratorType>(getCallee().getType()).getBody();
  FuncType resSig = getType().getBody();

  if (calleeSig.isThrows() || resSig.isThrows())
    return emitOpError("throwing function not supported");
  for (Type ty : resSig.getResults())
    if (!isa<NoneType>(ty))
      return emitOpError("result signature with output types not supported");

  bool expectPromotedMemOutputs =
      resSig.hasMemoryOnlyResult() && !calleeSig.hasMemoryOnlyResult();
  unsigned expectedArgsCount =
      calleeSig.getNumArguments() + unsigned(expectPromotedMemOutputs);
  if (resSig.getNumArguments() != expectedArgsCount) {
    return emitOpError("result signature has ")
           << resSig.getNumArguments()
           << " arguments, but the expected count is " << expectedArgsCount;
  }

  for (unsigned i = 0, e = resSig.getNumArguments(); i < e; ++i) {
    Type argTy = getOriginalArgType(i);
    Type calleeTy = getCalleeArgType(i);
    if (argTy == calleeTy)
      continue;

    PointerType argPtrTy = dyn_cast<PointerType>(argTy);
    if (!argPtrTy || argPtrTy.getElementType() != calleeTy) {
      return emitOpError("result signature argument #")
             << i << " type is " << argTy
             << " but callee signature argument is " << calleeTy;
    }
  }

  return success();
}

void CreateRegStubOp::build(mlir::OpBuilder &builder,
                            mlir::OperationState &state,
                            mlir::TypedAttr callee) {
  FuncType resultSig = getStubSignatureType(
      cast<FuncTypeGeneratorType>(callee.getType()).getBody());
  auto resultTy = GeneratorType::get(/*inputParamTypes=*/{}, resultSig);
  build(builder, state, resultTy, callee);
}

FuncType CreateRegStubOp::getStubSignatureType(FuncType calleeSign) {
  FunctionType values = calleeSign.getValues();

  // Check if type is a memory type that can be promoted to value.
  // These types will be wrapped in a memory struct.
  auto canLowerToRegPassable = [](Type ty, ArgConvention conv) {
    if (!hasAddress(conv))
      return false;

    PointerType ptrTy = dyn_cast<PointerType>(ty);
    if (!ptrTy)
      return false;
    auto structElemTy = dyn_cast<StructType>(ptrTy.getElementType());
    if (structElemTy && structElemTy.isDefinitelyMemoryOnly())
      return false;

    return true;
  };

  SmallVector<Type> newArgTypes;
  for (unsigned i = 0, e = values.getNumInputs(); i < e; ++i) {
    Type argTy = values.getInput(i);
    // Replace register-passable `!kgen.pointer<T> owned_in_mem` with
    // `!kgen.pointer<struct<(T) memoryOnly>> owned_in_mem`:
    // - It guarantees the pointer arguments won't be lowered to by-value.
    // - It also tells LLVM that arguments don't alias.
    if (canLowerToRegPassable(argTy, calleeSign.getArgConvention(i))) {
      PointerType ptrTy = cast<PointerType>(argTy);
      newArgTypes.push_back(PointerType::get(
          StructType::get(calleeSign.getContext(), ptrTy.getElementType(),
                          /*isMemoryOnly=*/true)));
    } else {
      // Other types aren't changed.
      newArgTypes.push_back(argTy);
    }
  }

  return FuncType::get(FunctionType::get(calleeSign.getContext(), newArgTypes,
                                         values.getResults()),
                       calleeSign.getArgConventions());
}

Type CreateRegStubOp::getOriginalArgType(unsigned index) {
  Type rawArgTy = getType().getBody().getValues().getInput(index);
  Type calleeArgTy = getCalleeArgType(index);
  // The type isn't transformed if it's identical to callee.
  if (rawArgTy == calleeArgTy)
    return rawArgTy;

  // Wrapped types are memory types of the form `pointer<struct<(T)
  // memoryOnly>`.
  if (!hasAddress(getType().getBody().getArgConvention(index)))
    return rawArgTy;

  PointerType ptrTy = dyn_cast<PointerType>(rawArgTy);
  if (!ptrTy)
    return rawArgTy;
  auto structElemTy = dyn_cast<StructType>(ptrTy.getElementType());
  auto numElements =
      structElemTy ? structElemTy.getNumElements() : std::nullopt;
  if (!structElemTy || !numElements || *numElements != 1 ||
      !structElemTy.isDefinitelyMemoryOnly())
    return rawArgTy;

  // Returns pointer<T>.
  auto elementTypes = structElemTy.getElementTypes();
  assert(elementTypes && "numElements succeeded, so elementTypes must too");
  return PointerType::get((*elementTypes)[0]);
}

Type CreateRegStubOp::getCalleeArgType(unsigned index) {
  // Some arguments might be promoted to outputs.
  FuncType calleeSigBase = getCalleeSignature().getBody();
  FuncType resSig = getType().getBody();
  bool promotedOutputs =
      resSig.hasMemoryOnlyResult() && !calleeSigBase.hasMemoryOnlyResult();
  if (!promotedOutputs)
    return calleeSigBase.getValues().getInput(index);

  ArgConvention conv = resSig.getArgConvention(index);
  // If `conv` is ByRefResult, the promoted output has to be this argument.
  if (conv == ArgConvention::ByRefResult)
    return calleeSigBase.getValues().getResult(0);

  // A different argument is promoted.
  return calleeSigBase.getValues().getInput(index);
}

//===----------------------------------------------------------------------===//
// StructExtractOp
//===----------------------------------------------------------------------===//

/// Given a struct type, return the type of the field at the specified index,
/// which may be parametric.
///
/// This uses ParamListGetAttr to extract from the struct's type list, which
/// automatically folds when both the struct and index are constant. For
/// parametric cases (e.g. parametric indices), it returns a ParamType that
/// will be resolved during elaboration.
static Type getStructFieldTypeAtIndex(StructType structType, TypedAttr index) {
  // The result type is the type extracted from the type list.  Extract the
  // element from the type list.  This automatically folds if constant.
  auto typeAttr =
      ParamListGetAttr::get(structType.getElementTypesVariadic(), index);
  return ParamType::get(typeAttr);
}

/// The type `indices` reaches from `container`, or a null type when a level is
/// not a struct. A parametric index gives a `ParamType` for elaboration to
/// resolve, unless every field it could name has the same type.
static Type getStructFieldTypeAtIndices(StructType container,
                                        ArrayRef<Attribute> indices) {
  Type current = container;
  for (Attribute index : indices) {
    auto structType = dyn_cast<StructType>(current);
    auto typedAttr = dyn_cast<TypedAttr>(index);
    if (!structType || !typedAttr)
      return {};
    current = getStructFieldTypeAtIndex(structType, typedAttr);
  }
  return current;
}

Type StructExtractOp::inferResultType(StructType containerType,
                                      ArrayRef<Attribute> indices) {
  FailureOr<StructIndexChain> chain = walkStructIndices(containerType, indices);
  if (failed(chain))
    return {};
  return chain->elementType;
}

void StructExtractOp::build(OpBuilder &b, OperationState &state,
                            Value structVal, unsigned fieldIdx) {
  build(b, state, structVal, ArrayRef<Attribute>{b.getIndexAttr(fieldIdx)});
}

void StructExtractOp::build(OpBuilder &b, OperationState &state,
                            Value structVal, ArrayRef<Attribute> indices) {
  build(b, state, structVal, b.getArrayAttr(indices));
}

void StructExtractOp::build(OpBuilder &b, OperationState &state,
                            Type resultType, Value structVal,
                            ArrayRef<Attribute> indices) {
  build(b, state, resultType, structVal, b.getArrayAttr(indices));
}

/// Name a resolved index chain in a diagnostic, as `index 0` or
/// `indices 0, 1`.
static std::string indicesToString(ArrayRef<int64_t> indices) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << (indices.size() == 1 ? "index " : "indices ");
  llvm::interleaveComma(indices, os);
  return out;
}

/// Verify the value type matches the struct element type `indices` reaches.
static LogicalResult verifyStructValueType(Operation *op, StructType container,
                                           ArrayAttr indices, Type valueType,
                                           StringRef valueKind) {
  if (indices.empty())
    return op->emitOpError("expected at least one index");

  Type current = container;
  SmallVector<int64_t> fields;
  for (Attribute index : indices) {
    auto typedAttr = dyn_cast<TypedAttr>(index);
    if (!typedAttr || !typedAttr.getType().isIndex())
      return op->emitOpError("expected an `index` attribute, got ") << index;

    // Only a type elaboration still has to resolve leaves the rest of the
    // chain unverifiable; a concrete non-struct has no field to walk into.
    auto structType = dyn_cast<StructType>(current);
    if (!structType) {
      if (isa<ParamType>(current))
        return success();
      return op->emitOpError("index walks into ") << current;
    }
    auto intAttr = dyn_cast<IntegerAttr>(index);
    if (!intAttr)
      return success();

    if (std::optional<SmallVector<Type>> elementTypes =
            structType.getElementTypes()) {
      size_t field = intAttr.getInt();
      if (field >= elementTypes->size()) {
        return op->emitOpError("element index ")
               << field << " out of bounds (>=" << elementTypes->size() << ")";
      }
    }
    current = getStructFieldTypeAtIndex(structType, typedAttr);
    fields.push_back(intAttr.getInt());
  }

  if (current != valueType) {
    return op->emitOpError(valueKind)
           << " type " << valueType << " does not match struct element type at "
           << indicesToString(fields) << ": " << current;
  }

  return success();
}

LogicalResult StructConcatOp::verify() {
  if (getStructs().empty())
    return emitOpError() << "expected at least one operand";

  std::optional<SmallVector<Type>> resultTypes = getType().getElementTypes();
  if (!resultTypes)
    return success();

  SmallVector<Type> operandTypes;
  for (Type type : getStructs().getTypes()) {
    std::optional<SmallVector<Type>> types =
        cast<StructType>(type).getElementTypes();
    if (!types)
      return success();
    llvm::append_range(operandTypes, *types);
  }

  if (operandTypes.size() != resultTypes->size()) {
    return emitOpError() << "operands have " << operandTypes.size()
                         << " elements but the result has "
                         << resultTypes->size();
  }
  for (auto [i, operandType, resultType] :
       llvm::enumerate(operandTypes, *resultTypes)) {
    if (!isEqualCanon(operandType, resultType)) {
      return emitOpError() << "element #" << i << " has type " << operandType
                           << " but the result has " << resultType;
    }
  }
  return success();
}

LogicalResult StructExtractOp::verify() {
  return verifyStructValueType(*this, getContainer().getType(), getIndices(),
                               getType(), "result");
}

LogicalResult StructExtractOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, Adaptor adaptor,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  auto emitError = [&](const Twine &msg) -> LogicalResult {
    return mlir::emitOptionalError(location, msg);
  };

  ValueRange operands = adaptor.getOperands();
  if (operands.size() != 1)
    return emitError("expected 1 operand");
  auto structType = dyn_cast<StructType>(operands.front().getType());
  if (!structType)
    return emitError("expected struct operand");

  ArrayAttr indices = adaptor.getIndices();
  if (!indices || indices.empty())
    return emitError("expected at least one index");

  Type resultType = getStructFieldTypeAtIndices(structType, indices.getValue());
  if (!resultType) {
    return emitError("indices do not walk concrete struct types, so the "
                     "result type cannot be inferred");
  }
  inferredReturnTypes.push_back(resultType);
  return success();
}

//===----------------------------------------------------------------------===//
// StructReplaceOp
//===----------------------------------------------------------------------===//

static ParseResult parseStructValueType(AsmParser &p, Type &valueType,
                                        Type structType, ArrayAttr indices) {
  FailureOr<StructIndexChain> chain =
      walkStructIndices(structType, indices.getValue());
  if (failed(chain)) {
    return p.emitError(p.getCurrentLocation(),
                       "indices do not walk concrete struct types, so the "
                       "value type cannot be inferred");
  }
  valueType = chain->elementType;
  return success();
}

static void printStructValueType(AsmPrinter &p, Operation *op, Type valueType,
                                 Type structType, ArrayAttr indices) {}

LogicalResult StructReplaceOp::verify() {
  // An insert is folded and lowered by rebuilding each level it walks, which
  // a parametric index gives no way to do.
  for (Attribute index : getIndices()) {
    if (!isa<IntegerAttr>(index))
      return emitOpError("expected a constant index, got ") << index;
  }

  return verifyStructValueType(*this, getContainer().getType(), getIndices(),
                               getValue().getType(), "operand");
}

//===----------------------------------------------------------------------===//
// StructGEPOp
//===----------------------------------------------------------------------===//

LogicalResult StructGEPOp::verify() {
  auto pointerType = dyn_cast<PointerType>(getContainer().getType());
  if (!pointerType)
    return emitOpError("expected pointer operand");

  ArrayAttr indices = getIndices();
  if (indices.empty())
    return emitOpError("expected at least one index");
  for (Attribute index : indices) {
    auto typedAttr = dyn_cast<TypedAttr>(index);
    if (!typedAttr || !typedAttr.getType().isIndex())
      return emitOpError("expected an `index` attribute, got ") << index;
  }

  Type elementType = pointerType.getElementType();
  SmallVector<int64_t> fields;
  for (auto [level, index] : llvm::enumerate(indices.getValue())) {
    // A parametric index resolves post-elaboration, so neither it nor anything
    // below it can be checked here.
    auto indexAttr = dyn_cast<IntegerAttr>(index);
    if (!indexAttr) {
      if (!isa<StructType, ParamType>(elementType)) {
        return emitOpError(
                   "expected pointer to struct or parametric type, got ")
               << elementType;
      }
      return success();
    }

    auto structType = dyn_cast<StructType>(elementType);
    if (!structType) {
      // Allow identity case: when input and output types are the same,
      // this is a no-op that can arise from single-element struct flattening.
      // For example, a single-element TrivialRegisterPassable struct
      // with an Int field gets flattened to just `index`, and accessing
      // field 0 becomes an identity operation.
      if (level == 0 && indices.size() == 1 &&
          getContainer().getType() == getType())
        return success();

      if (isa<ParamType>(elementType))
        return success();

      return emitOpError("constant index requires pointer to concrete struct "
                         "type, got ")
             << elementType;
    }

    auto numElements = structType.getNumElements();
    auto elementTypes = structType.getElementTypes();
    // Skip verification for parametric structs.
    if (!numElements || !elementTypes)
      return success();

    int64_t field = indexAttr.getInt();
    if (field < 0 || static_cast<size_t>(field) >= *numElements) {
      return emitOpError("struct field index ")
             << field << " is out of bounds for struct with " << *numElements
             << " elements";
    }
    elementType = (*elementTypes)[field];
    fields.push_back(field);
  }

  // Verify the result type matches the element type the chain reaches.
  if (getType().getElementType() != elementType &&
      !isa<ParamType>(getType().getElementType())) {
    return emitOpError("result element type ")
           << getType().getElementType()
           << " does not match struct element type " << elementType << " at "
           << indicesToString(fields);
  }

  return success();
}

void StructGEPOp::build(OpBuilder &builder, OperationState &result,
                        Value container, unsigned index) {
  build(builder, result, container, ArrayRef<int64_t>{index});
}

void StructGEPOp::build(OpBuilder &builder, OperationState &result,
                        Value container, ArrayRef<int64_t> indices) {
  auto pointerType = cast<PointerType>(container.getType());
  SmallVector<Attribute> indexAttrs =
      llvm::map_to_vector(indices, [&](int64_t index) -> Attribute {
        return builder.getIntegerAttr(builder.getIndexType(), index);
      });
  FailureOr<StructIndexChain> chain =
      walkStructIndices(pointerType.getElementType(), indexAttrs);
  assert(succeeded(chain) &&
         "TODO: build requires concrete struct type for no reason");
  build(builder, result,
        PointerType::get(chain->elementType, pointerType.getAddressSpace()),
        container, indexAttrs);
}

void StructGEPOp::build(OpBuilder &builder, OperationState &result,
                        Type resultType, Value container,
                        ArrayRef<Attribute> indices) {
  result.addOperands(container);
  result.addAttribute("indices", builder.getArrayAttr(indices));
  result.addTypes(resultType);
}

//===----------------------------------------------------------------------===//
// StructGEPOp - Custom Assembly Format
//===----------------------------------------------------------------------===//

// Syntax:
//   Constant index:   kgen.struct.gep %s[0] : <struct<(i32, i64)>>
//   Parametric index: kgen.struct.gep %s[I] : <struct<(i32, i64)>> -> <i64>
//   Nested indices, in any mix of the two:
//                     kgen.struct.gep %s[0][1] : <struct<(struct<(i32, i64)>)>>
//                     kgen.struct.gep %s[0][I] : <struct<(struct<(i32, i64)>)>>
//                       -> <i64>
//
// The result type is omitted when the indices walk concrete struct types, and
// is spelled after an arrow otherwise.

Type StructGEPOp::inferResultType(PointerType containerType,
                                  ArrayRef<Attribute> indices,
                                  std::string *reason) {
  FailureOr<StructIndexChain> chain =
      walkStructIndices(containerType.getElementType(), indices, reason);
  if (failed(chain))
    return {};
  return PointerType::get(chain->elementType, containerType.getAddressSpace());
}

ParseResult StructGEPOp::parse(OpAsmParser &parser, OperationState &result) {
  OpAsmParser::UnresolvedOperand container;
  SmallVector<Attribute> indices;
  Type containerType;

  // Parse: %container ('[' index ']')+
  if (parser.parseOperand(container))
    return failure();
  llvm::SMLoc indicesLoc = parser.getCurrentLocation();
  if (parseStructIndices(parser, indices))
    return failure();

  // Parse optional attributes
  if (parser.parseOptionalAttrDict(result.attributes))
    return failure();

  // Parse: ':' container_type
  if (parser.parseColon())
    return failure();

  containerType = PointerType::parse(parser);
  if (!containerType)
    return failure();

  // Determine result type: either inferred or explicit.
  Type resultType;
  if (succeeded(parser.parseOptionalArrow())) {
    // Explicit result type: -> <element_type>
    resultType = PointerType::parse(parser);
    if (!resultType)
      return failure();
  } else {
    std::string reason;
    resultType =
        inferResultType(cast<PointerType>(containerType), indices, &reason);
    if (!resultType) {
      return parser.emitError(indicesLoc)
             << "cannot infer the result type: " << reason
             << "; spell it out after `->`";
    }
  }

  // Resolve operand and set result
  if (parser.resolveOperand(container, containerType, result.operands))
    return failure();

  result.addAttribute("indices", parser.getBuilder().getArrayAttr(indices));
  result.addTypes(resultType);
  return success();
}

void StructGEPOp::print(OpAsmPrinter &p) {
  p << " " << getContainer();
  printStructIndices(p, getIndices().getValue());

  // Print optional attributes (excluding indices which is handled above)
  p.printOptionalAttrDict((*this)->getAttrs(), {"indices"});

  // Print: ':' container_type
  p << " : ";
  getContainer().getType().print(p);

  // Print the result type unless parse() would infer exactly this type.
  if (inferResultType(getContainer().getType(), getIndices().getValue()) !=
      getType()) {
    p << " -> ";
    getType().print(p);
  }
}

//===----------------------------------------------------------------------===//
// StructLoadIndirectOp
//===----------------------------------------------------------------------===//

LogicalResult StructLoadIndirectOp::inferReturnTypes(
    MLIRContext *ctx, std::optional<Location> loc, Adaptor adaptor,
    SmallVectorImpl<Type> &types) {
  auto structType = dyn_cast<StructType>(adaptor.getStructValue().getType());
  if (!structType)
    return mlir::emitError(loc.value_or(adaptor.getStructValue().getLoc()),
                           "expected !kgen.struct operand, not ")
           << adaptor.getStructValue().getType();
  // The result type is the same as the input type, but with a layer of pointers
  // stripped off. The struct type may be parametric, so we need to use the
  // ParamOperatorAttr to remove the pointer layer.
  auto mappedTypes = ParamOperatorAttr::get(
      POC::VariadicPtrRemoveMap, structType.getElementTypesVariadic());
  assert(structType.getDomain() != StructDomain::Value && "Unexpected domain");
  types.push_back(StructType::get(ctx, mappedTypes, /*memOnly*/ {},
                                  /*minAlign*/ {}, structType.getDomain()));
  return success();
}

//===----------------------------------------------------------------------===//
// VariantCreateOp
//===----------------------------------------------------------------------===//

static LogicalResult verifyVariantIndex(Operation *op, VariantType type,
                                        unsigned index) {
  if (index < type.getNumTypes())
    return success();
  return op->emitOpError("variant index ")
         << index << " is out of bounds in range [0, " << type.getNumTypes()
         << ")";
}

LogicalResult VariantCreateOp::verify() {
  if (failed(verifyVariantIndex(*this, getType(), getIndex())))
    return failure();
  Type elementType = getType().getType(getIndex());
  if (elementType == getOperand().getType())
    return success();
  return emitOpError("variant element at index ")
         << getIndex() << " expected type " << elementType
         << " but operand has type " << getOperand().getType();
}

static ParseResult parseVariantElementType(AsmParser &p, Type &type,
                                           Type variantType,
                                           IntegerAttr index) {
  unsigned i = index.getInt();
  auto variant = cast<VariantType>(variantType);
  if (i >= variant.getNumTypes()) {
    return p.emitError(p.getCurrentLocation(),
                       "variant index is out of bounds: ")
           << i;
  }
  type = variant.getType(i);
  return success();
}

static void printVariantElementType(AsmPrinter &p, Operation *op, Type type,
                                    Type variantType, IntegerAttr index) {}

//===----------------------------------------------------------------------===//
// VariantIsOp
//===----------------------------------------------------------------------===//

LogicalResult VariantIsOp::verify() {
  return verifyVariantIndex(*this, getVariant().getType(), getIndex());
}

//===----------------------------------------------------------------------===//
// VariantGetOp
//===----------------------------------------------------------------------===//

LogicalResult VariantGetOp::verify() {
  if (failed(verifyVariantIndex(*this, getVariant().getType(), getIndex())))
    return failure();
  Type elementType = getVariant().getType().getType(getIndex());
  if (elementType == getType())
    return success();
  return emitOpError("variant element at index ")
         << getIndex() << " expected type " << elementType
         << " but operand has type " << getType();
}

LogicalResult VariantGetOp::inferReturnTypes(MLIRContext *,
                                             std::optional<Location> loc,
                                             Adaptor adaptor,
                                             SmallVectorImpl<Type> &types) {
  unsigned index = adaptor.getIndex();
  auto variant = cast<VariantType>(adaptor.getVariant().getType());
  if (index >= variant.getNumTypes())
    return mlir::emitOptionalError(loc, "variant element index ", index,
                                   " is out of bounds");
  types.push_back(variant.getType(index));
  return success();
}

//===----------------------------------------------------------------------===//
// CompileOffloadOp
//===----------------------------------------------------------------------===//

static ParseResult parseCompileOffloadOp(OpAsmParser &p, TypedAttr &targetType,
                                         TypedAttr &emissionKind,
                                         TypedAttr &emissionOption,
                                         TypedAttr &emissionLinkOption,
                                         TypedAttr &func) {

  if (parseParamValue(p, targetType, KGEN::TargetType::get(p.getContext())) ||
      p.parseComma() || parseIndexParamValue(p, emissionKind) ||
      p.parseComma() || parseStringParam(p, emissionOption) || p.parseComma() ||
      parseStringParam(p, emissionLinkOption) || p.parseComma() ||
      parseTypeParamValue(p, func))
    return failure();
  return success();
}

static void printCompileOffloadOp(OpAsmPrinter &p, Operation *op,
                                  TypedAttr targetType, TypedAttr emissionKind,
                                  TypedAttr emissionOption,
                                  TypedAttr emissionLinkOption,
                                  TypedAttr func) {

  printParamValue(p, targetType, KGEN::TargetType::get(op->getContext()));
  p << ", ";
  printIndexParamValue(p, emissionKind);
  p << ", ";
  printParamValue(p, emissionOption);
  p << ", ";
  printParamValue(p, emissionLinkOption);
  p << ", ";
  printTypeParamValue(p, func);
}

/// If 'value' is defined by one or more rebinds, look through them.
Value RebindOp::strip(Value value) {
  while (auto rebind = value.getDefiningOp<RebindOp>())
    value = rebind.getInput();
  return value;
}

//===----------------------------------------------------------------------===//
// ConformanceOp
//===----------------------------------------------------------------------===//

ParseResult ConformanceOp::parse(OpAsmParser &parser, OperationState &result) {
  TraitSymbolAttr traitSymbol;
  if (parseTraitSymbol(parser, traitSymbol))
    return failure();
  result.addAttribute(getTraitSymbolAttrName(result.name), traitSymbol);

  // Parse the body region.
  Region *body = result.addRegion();
  if (parser.parseRegion(*body))
    return failure();

  // Ensure the region has at least one block (required by SizedRegion<1>).
  if (body->empty())
    body->emplaceBlock();

  // Parse optional "where" clause for conditional conformance.
  // Use a trivially true constraint when no "where" clause is present.
  ConstraintAttr constraint;
  if (succeeded(parser.parseOptionalKeyword("where"))) {
    if (parser.parseAttribute(constraint))
      return failure();
  } else {
    constraint = getUnconditionalConstraint(parser.getContext());
  }
  result.addAttribute(getConstraintAttrName(result.name), constraint);

  // Parse the optional attribute dictionary.
  if (parser.parseOptionalAttrDictWithKeyword(result.attributes))
    return failure();

  return success();
}

void ConformanceOp::print(OpAsmPrinter &p) {
  p << " ";
  printTraitSymbol(p, getTraitSymbol());
  p << " ";
  p.printRegion(getBody(), /*printEntryBlockArgs=*/false,
                /*printBlockTerminators=*/true);

  // Print "where <constraint>" only for conditional conformance constraints.
  // Trivially true constraints (unconditional conformance) are not printed.
  if (ConstraintAttr constraint = getConstraint();
      !isTriviallyTrueConstraint(constraint)) {
    p << " where ";
    p.printAttribute(constraint);
  }

  // Print the attribute dictionary, excluding the constraint and trait symbol
  // since they're handled specially above.
  p.printOptionalAttrDictWithKeyword(
      (*this)->getAttrs(), {getTraitSymbolAttrName(), getConstraintAttrName()});
}

///===----------------------------------------------------------------------===//
// ODS-Generated Definitions
//===----------------------------------------------------------------------===//

#define GET_OP_CLASSES
#include "Mojo/KGENDialect/KGEN.cpp.inc"
