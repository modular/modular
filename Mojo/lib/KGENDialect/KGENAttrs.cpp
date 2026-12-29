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

#include "Mojo/KGENDialect/KGENAttrs.h"
#include "Mojo/Interpreter/InterpreterAttrs.h"
#include "Mojo/KGENDialect/CompilerCaches.h"
#include "Mojo/KGENDialect/FoldUtils.h"
#include "Mojo/KGENDialect/KGENDType.h"
#include "Mojo/KGENDialect/KGENDialect.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/KGENParameters.h"
#include "Mojo/KGENDialect/KGENUtils.h"
#include "Mojo/KGENDialect/ParameterEvaluator.h"
#include "Mojo/KGENDialect/PropositionFold.h"
#include "Mojo/Support/CompilerProfiling.h"
#include "Support/AssertStream.h"
#include "Support/Compiler/MLIRDType.h"
#include "Support/Compiler/OperationUtils.h"
#include "Support/MDialect/MAttrs.h"
#include "Support/MDialect/MTypeInterfaces.h"
#include "Support/STLExtras.h"
#include "mlir/Dialect/PDL/IR/PDLOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Support/DebugStringHelper.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetOperations.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Mutex.h"
#include "llvm/TargetParser/Triple.h"
#include <numeric>

using namespace M;
using namespace KGEN;

// Provide implementations for the enums we use.
#include "Mojo/KGENDialect/KGENEnums.cpp.inc"

//===----------------------------------------------------------------------===//
// ODS Boilerplate
//===----------------------------------------------------------------------===//

namespace mlir {
/// Parse a dtype.
template <>
struct FieldParser<KGENDType> {
  static FailureOr<KGENDType> parse(AsmParser &parser) {
    StringRef value;
    if (parser.parseKeyword(&value))
      return failure();
    return KGENDType::getFromString(value);
  }
};
} // namespace mlir

//===----------------------------------------------------------------------===//
// KGENDialect attribute support
//===----------------------------------------------------------------------===//

void KGENDialect::registerAttributes() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "Mojo/KGENDialect/KGENAttrs.cpp.inc"
      >();

  // Deduplicated compound expressions. A compound attribute is omitted when a
  // label on it would be noise or mark nothing visible: references and
  // constants are cheap to reprint; SugarAttr and type references print the
  // same as the form they wrap; ParamListAttr splats its elements into the
  // parent without delimiters, so a label would appear to mark only the first
  // element. StructAttr and VariantAttr are constants, but unlike a scalar
  // constant their fields can repeat a shared subvalue, so reprinting one can
  // grow exponentially with nesting.
  registerNonTrivialParamAttrs<
      ParamOperatorAttr, ParamIdenticalAttr, PropositionChainAttr,
      BindParamsAttr, CastFromBuiltinAttr, CastToBuiltinAttr,
      TypeConformsToTraitAttr, UpcastAttr, DowncastAttr, ExtensionAttr,
      QuoteAttr, GeneratorAttr, FuncPtrBitcastAttr, GetWitnessAttr,
      ParamListReduceAttr, ParamListTabulateAttr, ParamListSizeAttr,
      ParamListGetAttr, ParamListConcatAttr, TypeTreeRecAttr, GetTypeNameAttr,
      GetBaseTypeNameAttr, StructFieldTypesAttr, StructFieldNamesAttr,
      StructFieldIndexByNameAttr, StructFieldTypeByNameAttr,
      StructFieldHasDefaultAttr, StructFieldDefaultAttr,
      StructFieldOffsetByIndexAttr, StructFieldOffsetByNameAttr,
      GetNumAnnotationsAttr, GetAnnotationValueAttr, GetAnnotationTypeAttr,
      StructAttr, VariantAttr>();
}

//===----------------------------------------------------------------------===//
// Type Reference Resolution
//===----------------------------------------------------------------------===//

namespace M::KGEN {
TypedAttr getTypeRefForTypeValueIfResolved(TypedAttr typeRef) {
  typeRef = SugarAttr::strip(typeRef);
  // An extension's underlying type identity is its anchor.
  typeRef = ExtensionAttr::strip(typeRef);
  if (isa<TypeGeneratorRefAttr, TypeInstanceRefAttr>(typeRef))
    return typeRef;

  auto typeParam = dyn_cast<TypeParamAttr>(typeRef);
  if (!typeParam)
    return {};

  auto typeValueType = sugarDynCast<TypeValueType>(typeParam.getTypeValue());
  if (!typeValueType)
    return {};

  typeRef = SugarAttr::strip(typeValueType.getTypeValue());
  if (isa<TypeGeneratorRefAttr, TypeInstanceRefAttr>(typeRef))
    return typeRef;
  return {};
}
} // namespace M::KGEN

//===----------------------------------------------------------------------===//
// EmitAsAttr
//===----------------------------------------------------------------------===//

bool EmitAsAttr::classof(Attribute attr) {
  auto intAttr = ::dyn_cast<IntegerAttr>(attr);
  if (!intAttr)
    return false;

#ifndef MODULAR_PRODUCTION
  return ::isa<IndexType>(intAttr.getType()) &&
         contains_if(
             ArrayRef{
                 EmitAs::ASM,
                 EmitAs::LLVM,
                 EmitAs::LLVM_OPT,
                 EmitAs::OBJECT,
                 EmitAs::LLVM_BITCODE,
                 EmitAs::LLVM_OPT_BITCODE,
             },
             [&](EmitAs kind) { return (int)kind == intAttr.getInt(); });
#else
  return ::isa<IndexType>(intAttr.getType()) &&
         contains_if(
             ArrayRef{
                 EmitAs::ASM,
                 EmitAs::LLVM,
                 EmitAs::LLVM_OPT,
                 EmitAs::OBJECT,
                 EmitAs::LLVM_BITCODE,
                 EmitAs::LLVM_OPT_BITCODE,
             },
             [&](EmitAs kind) { return (int)kind == intAttr.getInt(); });
#endif
}

EmitAsAttr EmitAsAttr::get(MLIRContext *ctx, EmitAs val) {
  return ::cast<EmitAsAttr>(Builder(ctx).getIndexAttr((int)val));
}

EmitAs EmitAsAttr::getValue() const { return (EmitAs)getInt(); }

//===----------------------------------------------------------------------===//
// QuoteAttr
//===----------------------------------------------------------------------===//

bool QuoteAttr::isConstant() const {
  return !EscapingReferenceFinder::check(*this);
}

//===----------------------------------------------------------------------===//
// ParamListAttr
//===----------------------------------------------------------------------===//

/// The variadic attribute is a constant if all element values are constants.
bool ParamListAttr::isConstant() const {
  return llvm::all_of(getValues(), ParameterAttr::isSimpleConstant) &&
         !isParameterizedType(getType());
}

LogicalResult
ParamListAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                      ArrayRef<TypedAttr> values, ParamListType type) {
  Type elementType = type.getElementType();
  for (auto [idx, value] : llvm::enumerate(values))
    if (value.getType() != elementType)
      return emitError() << "variadic sequence element #" << idx << " has type "
                         << value.getType() << " but expected " << elementType;
  return success();
}

static ParseResult parseVariadicValue(AsmParser &p,
                                      SmallVector<TypedAttr> &values,
                                      ParamListType type) {
  return p.parseCommaSeparatedList([&] {
    return parseParamValue(p, values.emplace_back(), type.getElementType());
  });
}

OptionalParseResult ParamListType::parseValue(AsmParser &p,
                                              TypedAttr &value) const {
  if (failed(p.parseOptionalLSquare()))
    return std::nullopt;
  if (succeeded(p.parseOptionalRSquare())) {
    value = ParamListAttr::get({}, *this);
    return mlir::success();
  }
  SmallVector<TypedAttr> values;
  if (failed(parseVariadicValue(p, values, *this)))
    return failure();
  value = ParamListAttr::get(values, *this);
  return p.parseRSquare();
}

LogicalResult ParamListType::printValue(AsmPrinter &p, TypedAttr value,
                                        KGENParamPrinter &printer) const {
  auto variadic = ::dyn_cast<ParamListAttr>(value);
  if (!variadic)
    return failure();
  p << '[';
  llvm::interleaveComma(variadic.getValues(), p, [&](TypedAttr value) {
    printer.printParamValue(p, value);
  });
  p << ']';
  return success();
}

//===----------------------------------------------------------------------===//
// Variadic-related pAttr
//===----------------------------------------------------------------------===//

// If not folded, they are not a constant.
bool ParamListReduceAttr::isConstant() const { return false; }
bool ParamListSizeAttr::isConstant() const { return false; }
bool ParamListGetAttr::isConstant() const { return false; }
bool ParamListTabulateAttr::isConstant() const { return false; }
bool ParamListConcatAttr::isConstant() const { return false; }
bool TypeTreeRecAttr::isConstant() const { return false; }

LogicalResult
ParamListReduceAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                            Type type, TypedAttr base, TypedAttr variadic,
                            TypedAttr mapper) {
  if (type != base.getType())
    return emitError() << "mismatch between reduce base value type and output "
                          "type, expected output type: "
                       << type << ", got: " << base.getType();

  auto toApply = dyn_cast<GeneratorType>(mapper.getType());
  auto srcTp = dyn_cast<ParamListType>(variadic.getType());

  if (!toApply || !srcTp)
    return emitError()
           << "expected an input of variadic type and a GeneratorAttr for "
              "the mapper";

  // Adjust the depth by -1 before type comparison, since the generator attr
  // increases the depth by one.
  IndexDepthAdjuster adjuster(-1);
  toApply = cast<GeneratorType>(adjuster.replace(toApply));

  // Verify that the mapper takes (base, *Ts, index) as input.
  ArrayRef<Type> mapperInputTps = toApply.getInputParamTypes();
  if (mapperInputTps.size() != 3)
    return emitError() << "expected a GeneratorAttr that takes 3 argument";

  if (base.getType() != mapperInputTps[0] || srcTp != mapperInputTps[1] ||
      mapperInputTps[2] != IndexType::get(type.getContext()))
    return emitError() << "expected a GeneratorAttr that takes ["
                       << base.getType() << " ," << srcTp << ", "
                       << "index] for the mapper, but got ["
                       << mapperInputTps[0] << ", " << mapperInputTps[1] << ", "
                       << mapperInputTps[2] << "]";

  if (toApply.getBody() != type)
    return emitError() << "expected a GeneratorAttr with an output type of"
                       << type << ", but got " << toApply.getBody();

  return success();
}

LogicalResult
ParamListTabulateAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                              ParamListType type, TypedAttr count,
                              TypedAttr generator) {
  if (!isa<IndexType>(count.getType()))
    return emitError() << "expected 'index' type for count, got: "
                       << count.getType();

  auto genType = dyn_cast<GeneratorType>(generator.getType());
  if (!genType)
    return emitError() << "expected generator to have GeneratorType, got: "
                       << generator.getType();

  IndexDepthAdjuster adjuster(-1);
  genType = cast<GeneratorType>(adjuster.replace(genType));
  ArrayRef<Type> inputTps = genType.getInputParamTypes();
  if (inputTps.size() != 1 || inputTps[0] != IndexType::get(type.getContext()))
    return emitError()
           << "expected generator to take single index parameter, got "
           << inputTps.size() << " parameter(s)";

  if (genType.getBody() != type.getElementType())
    return emitError()
           << "expected generator body type to match variadic element type: "
           << type.getElementType() << ", got: " << genType.getBody();

  return success();
}

LogicalResult
TypeTreeRecAttr::verify(function_ref<InFlightDiagnostic()> emitError, Type type,
                        TypedAttr trait, TypedAttr step, TypedAttr node) {
  auto genType = dyn_cast<GeneratorType>(step.getType());
  if (!genType)
    return emitError() << "expected step to have GeneratorType, got: "
                       << step.getType();

  IndexDepthAdjuster raise(1);
  ArrayRef<Type> inputTps = genType.getInputParamTypes();
  auto resultsType = ParamListType::get(type);
  if (inputTps.size() != 2 || inputTps[1] != raise.replace(resultsType) ||
      genType.getBody() != raise.replace(type))
    return emitError() << "expected a step of type [N, " << resultsType << "] "
                       << type << ", got: " << step.getType();

  // Trait types are only known before LIT lowering, where each composition
  // already lists every trait it inherits.
  // TODO: Respect `where` constraints.
  auto traitParam = sugarDynCast<TypeParamAttr>(trait);
  auto have = traitParam ? sugarDynCast<TraitSymbolInterface>(
                               raise.replace(traitParam.getTypeValue()))
                         : TraitSymbolInterface();
  auto need = sugarDynCast<TraitSymbolInterface>(inputTps[0]);
  if (have && need) {
    DenseSet<TraitSymbolAttr> haveSet(have.getTraitSymbols().begin(),
                                      have.getTraitSymbols().end());
    if (!llvm::set_is_subset(need.getTraitSymbols(), haveSet))
      return emitError() << "expected step to accept " << traitParam
                         << ", got: " << inputTps[0];
  }

  return success();
}

TypedAttr ParamListTabulateAttr::get(ParamListType type, TypedAttr count,
                                     TypedAttr generator) {
  // We can always fold an empty tabulate.
  auto cntAttr = sugarDynCast<IntegerAttr>(count);
  if (cntAttr && cntAttr.getInt() == 0)
    return ParamListAttr::get({}, type);

  // Defer to evaluateWithContext when we don't have an evaluation context
  // (e.g. we can't specialize the generator here).
  return Base::get(type.getContext(), type, count, generator);
}

TypedAttr ParamListTabulateAttr::getChecked(
    function_ref<::mlir::InFlightDiagnostic()> emitError, ParamListType type,
    TypedAttr count, TypedAttr generator) {
  if (failed(verify(emitError, type, count, generator)))
    return {};
  return get(type, count, generator);
}

LogicalResult
ParamListSizeAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                          TypedAttr variadic) {
  if (!isa<ParamListType>(variadic.getType()))
    return emitError() << "expected a 'variadic' type for the count, got: "
                       << variadic.getType();
  return success();
}

TypedAttr ParamListSizeAttr::get(TypedAttr variadic) {
  // Canonicalize upcast on param_list.
  variadic = UpcastAttr::strip(variadic);
  auto vaAttr = sugarDynCast<ParamListAttr>(variadic);
  if (vaAttr)
    return IntegerAttr::get(IndexType::get(variadic.getContext()),
                            vaAttr.getValues().size());

  return Base::get(variadic.getContext(), variadic);
}

TypedAttr ParamListSizeAttr::getChecked(
    function_ref<::mlir::InFlightDiagnostic()> emitError, TypedAttr variadic) {
  if (failed(verify(emitError, variadic)))
    return {};
  return get(variadic);
}

LogicalResult
ParamListGetAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                         Type type, TypedAttr variadic, TypedAttr index) {
  auto variadicType = dyn_cast<ParamListType>(variadic.getType());
  if (!variadicType)
    return emitError()
           << "expected a 'variadic' type for the variadic operand, "
              "got: "
           << variadic.getType();
  if (type && type != variadicType.getElementType())
    return emitError() << "type must match variadic element type, expected: "
                       << variadicType.getElementType() << ", got: " << type;
  if (!isa<IndexType>(index.getType()))
    return emitError() << "expected 'index' type for the index, got: "
                       << index.getType();
  return success();
}

TypedAttr ParamListGetAttr::get(TypedAttr variadic, TypedAttr index) {
  if (auto vaAttr = sugarDynCast<ParamListAttr>(variadic)) {
    auto idxAttr = sugarDynCast<IntegerAttr>(index);
    // If the index is known-constant and in-range, we can simplify it.
    if (idxAttr && size_t(idxAttr.getInt()) < vaAttr.getValues().size())
      return vaAttr.getValues()[size_t(idxAttr.getInt())];

    // Fold if all elements are the same (e.g. if there is only one element!).
    if (!vaAttr.getValues().empty()) {
      auto first = vaAttr.getValues()[0];
      if (llvm::all_of(vaAttr.getValues().drop_front(),
                       [&](auto elt) { return elt == first; }))
        return first;
    }
  }

  auto resultType = cast<ParamListType>(variadic.getType()).getElementType();

  // Canonicalize upcast out of the variadic list:
  //   From: variadic_get<upcast<!Copyable> : !AnyType> : !AnyType
  // To: upcast<variadic_get<Copyable> : !Copyable> : !AnyType
  if (auto upcast = sugarDynCast<UpcastAttr>(variadic)) {
    TypedAttr originalVA = upcast.getInputTypeValue();
    if (!isa<ParamListType>(originalVA.getType()))
      return {};
    auto beforeCast = ParamListGetAttr::get(originalVA, index);
    return UpcastAttr::get(resultType, beforeCast);
  }

  return Base::get(variadic.getContext(), resultType, variadic, index);
}

TypedAttr ParamListGetAttr::getChecked(
    function_ref<::mlir::InFlightDiagnostic()> emitError, TypedAttr variadic,
    TypedAttr index) {
  if (failed(verify(emitError, /*type*/ {}, variadic, index)))
    return {};
  return get(variadic, index);
}

LogicalResult
ParamListConcatAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                            ParamListType type, TypedAttr variadics) {

  auto toConcatVA = dyn_cast<ParamListType>(variadics.getType());
  if (!toConcatVA)
    return emitError() << "expected to concat a variadic of variadic values";

  if (type != toConcatVA.getElementType())
    return emitError() << "mismatch between variadics to concatenate and "
                          "output type, expected output type: "
                       << type << ", got:" << toConcatVA.getElementType();

  return success();
}

TypedAttr ParamListConcatAttr::get(ParamListType type, TypedAttr variadics) {
  auto va = sugarDynCast<ParamListAttr>(variadics);
  if (!va)
    return Base::get(type.getContext(), type, variadics);

  size_t concatLen = 0;
  bool fullyResolved = true;
  SmallVector<ParamListAttr> elts =
      llvm::map_to_vector(va.getValues(), [&](TypedAttr elt) {
        auto vaElt = sugarDynCast<ParamListAttr>(elt);
        concatLen += (vaElt ? vaElt.getValues().size() : 0);
        fullyResolved = fullyResolved && vaElt;
        return vaElt;
      });

  if (!fullyResolved)
    return Base::get(type.getContext(), type, variadics);

  // Fold the attribute aggressively whenever possible upon creation.
  SmallVector<TypedAttr> concatElts;
  concatElts.reserve(concatLen);
  for (auto elt : elts)
    concatElts.append(elt.getValues().begin(), elt.getValues().end());

  return ParamListAttr::get(concatElts, type);
}

TypedAttr ParamListConcatAttr::getChecked(
    function_ref<::mlir::InFlightDiagnostic()> emitError, ParamListType type,
    TypedAttr variadics) {
  if (failed(verify(emitError, type, variadics)))
    return {};
  return get(type, variadics);
}

TypedAttr ParamListConcatAttr::get(ArrayRef<TypedAttr> paramLists) {
  assert(!paramLists.empty());
  auto retType = cast<ParamListType>(paramLists.front().getType());
  return ParamListConcatAttr::get(
      retType, ParamListAttr::get(paramLists, ParamListType::get(retType)));
}

TypedAttr
ParamListConcatAttr::getChecked(function_ref<InFlightDiagnostic()> emitError,
                                ArrayRef<TypedAttr> paramLists) {
  if (paramLists.empty()) {
    emitError() << "expected to concat a non-empty array of paramLists";
    return {};
  }
  auto paramListsType = paramLists.front().getType();
  if (isa<ParamListType>(paramListsType) &&
      llvm::all_of(paramLists, [&](TypedAttr paramList) {
        return paramListsType == paramList.getType();
      })) {
    return get(paramLists);
  }
  emitError() << "expected to concat param list with the same type";
  return {};
}
//===----------------------------------------------------------------------===//
// UnknownAttr
//===----------------------------------------------------------------------===//

bool UnknownAttr::isConstant() const { return !isParameterizedType(getType()); }

//===----------------------------------------------------------------------===//
// SingletonAttr
//===----------------------------------------------------------------------===//

bool SingletonAttr::isConstant() const {
  return !isParameterizedType(getType());
}

//===----------------------------------------------------------------------===//
// NoneAttr
//===----------------------------------------------------------------------===//

Type NoneAttr::getType() const { return KGEN::NoneType::get(getContext()); }

bool NoneAttr::isConstant() const { return true; }

//===----------------------------------------------------------------------===//
// ParamDeclRefAttr
//===----------------------------------------------------------------------===//

/// A parameter reference forms the basis of a non-constant parameter attribute.
bool ParamDeclRefAttr::isConstant() const { return false; }

/// Sort the parameter references by name.
bool ParamDeclRefAttr::isLessThan(Attribute rhs) const {
  auto ref = ::cast<ParamDeclRefAttr>(rhs);
  return getName().getValue() < ref.getName().getValue();
}

//===----------------------------------------------------------------------===//
// ParamIndexRefAttr
//===----------------------------------------------------------------------===//

/// A parameter reference is not a constant by definition.
bool ParamIndexRefAttr::isConstant() const { return false; }

/// Sort index references by index then kind.
bool ParamIndexRefAttr::isLessThan(Attribute rhs) const {
  auto ref = ::cast<ParamIndexRefAttr>(rhs);
  return std::make_tuple(getDepth(), getIndex()) <
         std::make_tuple(ref.getDepth(), ref.getIndex());
}

//===----------------------------------------------------------------------===//
// TypeParamAttr
//===----------------------------------------------------------------------===//

Attribute TypeParamAttr::parse(AsmParser &p, Type type) {
  if (p.parseLess())
    return {};

  TypedAttr value;
  OptionalParseResult result =
      parseTypeValueBody(p, value, type, parseOptionalKGENType);
  if (!result.has_value()) {
    p.emitError(p.getCurrentLocation(), "expected a type value");
    return {};
  }

  if (failed(*result) || p.parseGreater())
    return {};
  return value;
}

void TypeParamAttr::print(AsmPrinter &p) const {
  p << '<';
  void (*typePrinter)(AsmPrinter &, Type) = &printKGENType; // Select overload.
  printTypeValueBody(p, *this, typePrinter);
  p << '>';
}

TypedAttr TypeParamAttr::get(MLIRContext *ctx, Type typeValue, Type mlirType,
                             Type metaType) {
  // If this is a trivial mlir Type (i.e. has identical type & value
  // representation), and the trivial type is a ParamType, then we're
  // unwrapping a wrapper. Remove this to keep the types canonical.
  if (isEqualCanon(mlirType, typeValue)) {
    TypedAttr result;
    if (auto refType = dyn_cast<ParamType>(mlirType))
      result = refType.getParam();
    if (auto typeValueType = dyn_cast<TypeValueType>(mlirType))
      result = typeValueType.getTypeValue();
    if (result && isEqualCanon(result.getType(), metaType))
      return ParamOperatorAttr::getRebind(result, metaType);
  }

  if (auto typeValueType = dyn_cast<TypeValueType>(typeValue)) {
    // Unwrap immediately-nested TypeParamAttr as the typeValue. This is
    // casting the metatype of the inner type constant.
    if (auto innerTypeConstant =
            sugarDynCast<TypeParamAttr>(typeValueType.getTypeValue()))
      typeValue = innerTypeConstant.getTypeValue();

    // Unwrap identity type parameter wrapper.
    if (auto paramType = dyn_cast<ParamType>(mlirType)) {
      if (paramType.getParam() == typeValueType.getTypeValue() &&
          paramType.getParam().getType() == metaType)
        return paramType.getParam();
    }
  }

  return Base::get(ctx, typeValue, mlirType, metaType);
}

TypedAttr TypeParamAttr::get(Type typeValue, Type mlirType, Type type) {
  return get(typeValue.getContext(), typeValue, mlirType, type);
}

TypedAttr TypeParamAttr::get(Type mlirType, Type type) {
  return get(mlirType.getContext(), mlirType, mlirType, type);
}

TypeParamAttr TypeParamAttr::getFromBytecode(Type typeValue, Type mlirType,
                                             Type type) {
  return Base::get(mlirType.getContext(), typeValue, mlirType, type);
}

bool TypeParamAttr::isConstant() const {
  return !isParameterizedType(getMlirType()) &&
         !isParameterizedType(getTypeValue());
}

bool TypeParamAttr::hasIdenticalRepresentation() {
  return getMlirType() == getTypeValue();
}

//===----------------------------------------------------------------------===//
// Upcast/DowncastAttr
//===----------------------------------------------------------------------===//

template <typename CastAttr>
static TypedAttr getCastAttr(Type type, TypedAttr inputTypeValue) {
  if (type == inputTypeValue.getType())
    return inputTypeValue;

  // If this is a constant type coming in, we can fold this.  If not, stage it
  // until elaboration.
  if constexpr (std::is_same_v<CastAttr, UpcastAttr>) {
    if (auto typeAttr = sugarDynCast<TypeParamAttr>(inputTypeValue)) {
      return TypeParamAttr::get(typeAttr.getTypeValue(), typeAttr.getMlirType(),
                                type);
    }
  }

  // This is a constant variadic of type value, fold each elements.
  if (auto variadicAttr = sugarDynCast<ParamListAttr>(inputTypeValue)) {
    auto dstVATp = cast<ParamListType>(type);
    Type elemTp = dstVATp.getElementType();

    SmallVector<TypedAttr> converted;
    for (auto typeValue : variadicAttr.getValues())
      converted.push_back(getCastAttr<CastAttr>(elemTp, typeValue));

    return ParamListAttr::get(converted, dstVATp);
  }

  // FIXME(MOCO-3601): unified upcast/downcast.
  // upcast(upcast(x)) = upcast(x)
  if constexpr (std::is_same_v<CastAttr, UpcastAttr>) {
    if (auto upcast = sugarDynCast<UpcastAttr>(inputTypeValue))
      return CastAttr::get(type, upcast.getInputTypeValue());

    // NOTE, we don't fold upcast(downcast(x) : ft) : tt to `downcast(x) : tt`:
    // We need to preserve the intended downcast information.
  }

  if constexpr (std::is_same_v<CastAttr, DowncastAttr>) {
    // TODO: Maybe we should combine two downcast with a combined trait type and
    // then wrapped in a upcast as well. But the folding seems good enough for
    // now.

    // downcast(downcast(x)) = downcast(x)
    if (auto downcast = sugarDynCast<DowncastAttr>(inputTypeValue))
      return DowncastAttr::get(type, downcast.getInputTypeValue());

    // If we are downcasting an upcasted type value, we can not guarantee that
    // the outcome is an upcast. However, we can still fold it to a downcast,
    // and downcast knows how to fold it back to an upcast when it is provable.
    if (auto upcast = sugarDynCast<UpcastAttr>(inputTypeValue))
      return DowncastAttr::get(type, upcast.getInputTypeValue());
  }

  return CastAttr::Base::get(type.getContext(), type, inputTypeValue);
}

TypedAttr UpcastAttr::get(Type type, TypedAttr inputTypeValue) {
  return getCastAttr<UpcastAttr>(type, inputTypeValue);
}
TypedAttr DowncastAttr::get(Type type, TypedAttr inputTypeValue) {
  return getCastAttr<DowncastAttr>(type, inputTypeValue);
}

template <typename CastAttr>
static LogicalResult
verifyCastAttr(function_ref<mlir::InFlightDiagnostic()> emitError, Type type,
               TypedAttr inputTypeValue) {
  bool isInputVA = isa<ParamListType>(inputTypeValue.getType());
  bool isResultVA = isa<ParamListType>(type);
  if (isInputVA != isResultVA)
    return emitError()
           << "must be casting from a variadic type to a variadic type";
  // NOTE: we should also verify that the output type must be a trait type, but
  // we don't have access to LIT::TraitType here due to build dependency.
  return success();
}

LogicalResult
UpcastAttr::verify(function_ref<mlir::InFlightDiagnostic()> emitError,
                   Type type, TypedAttr inputTypeValue) {
  return verifyCastAttr<UpcastAttr>(emitError, type, inputTypeValue);
}
LogicalResult
DowncastAttr::verify(function_ref<mlir::InFlightDiagnostic()> emitError,
                     Type type, TypedAttr inputTypeValue) {
  return verifyCastAttr<DowncastAttr>(emitError, type, inputTypeValue);
}

TypedAttr
UpcastAttr::getChecked(function_ref<::mlir::InFlightDiagnostic()> emitError,
                       Type type, TypedAttr inputTypeValue) {
  if (failed(verify(emitError, type, inputTypeValue)))
    return {};
  return get(type, inputTypeValue);
}
TypedAttr
DowncastAttr::getChecked(function_ref<::mlir::InFlightDiagnostic()> emitError,
                         Type type, TypedAttr inputTypeValue) {
  if (failed(verify(emitError, type, inputTypeValue)))
    return {};
  return get(type, inputTypeValue);
}

bool UpcastAttr::isConstant() const { return false; }
bool DowncastAttr::isConstant() const { return false; }
bool ExtensionAttr::isConstant() const { return false; }

TypedAttr DowncastAttr::getTypeRefIfResolved() {
  return getTypeRefForTypeValueIfResolved(getInputTypeValue());
}

//===----------------------------------------------------------------------===//
// TypeConformsToAttr
//===----------------------------------------------------------------------===//

Type TypeConformsToTraitAttr::getType() const {
  return SIMDType::getScalarBoolType(getContext());
}

TypedAttr TypeConformsToTraitAttr::get(TypedAttr typeValue,
                                       TypedAttr traitType) {
  // An upcast only widens the metatype, so dropping it keeps the narrower
  // metatype that conformance checking reads as evidence. Downcast, rebind and
  // extension stay: their metatype can be what proves the conformance.
  typeValue = UpcastAttr::strip(typeValue);
  SmallVector<TypedAttr> inputs;
  if (auto lst = sugarDynCast<ParamListAttr>(typeValue)) {
    for (TypedAttr input : lst.getValues())
      inputs.push_back(UpcastAttr::strip(input));
  } else {
    inputs.push_back(typeValue);
  }

  // conforms_to([], whatever...) is always true.
  if (inputs.empty())
    return {SIMDAttr::getScalarBool(typeValue.getContext(), true)};

  SmallVector<TypedAttr> conjuncts;
  conjuncts.reserve(inputs.size());
  for (TypedAttr input : inputs)
    conjuncts.push_back(Base::get(typeValue.getContext(), input, traitType));
  if (conjuncts.size() == 1)
    return conjuncts.front();

  return ParamOperatorAttr::get(POC::And, conjuncts);
}

TypedAttr TypeConformsToTraitAttr::getChecked(
    function_ref<InFlightDiagnostic()> emitError, TypedAttr typeValue,
    TypedAttr traitType) {
  return get(typeValue, traitType);
}

TypedAttr TypeConformsToTraitAttr::get(MLIRContext *ctx, TypedAttr typeValue,
                                       TypedAttr traitType) {
  return get(typeValue, traitType);
}

TypedAttr TypeConformsToTraitAttr::getChecked(
    function_ref<InFlightDiagnostic()> emitError, MLIRContext *ctx,
    TypedAttr typeValue, TypedAttr traitType) {
  return get(typeValue, traitType);
}

std::optional<ArrayRef<TraitSymbolAttr>>
TypeConformsToTraitAttr::getTraitSymbols() const {
  if (auto traitType = sugarDynCast<TypeParamAttr>(getTraitType())) {
    Type traitTypeValue = traitType.getTypeValue();
    if (auto traitSymType = sugarDynCast<TraitSymbolInterface>(traitTypeValue))
      return traitSymType.getTraitSymbols();
  }

  // Else, return nullopt; the trait value itself is not yet concrete, it
  // proves nothing.
  return std::nullopt;
}

FailureOr<TypedAttr>
TypeConformsToTraitAttr::simplify(StructDeclInterface traitTableOp,
                                  ParameterEvaluator &evaluator) const {
  std::optional<ArrayRef<TraitSymbolAttr>> traitSymbols = getTraitSymbols();
  // Trait value is not yet concrete, don't fold.
  if (!traitSymbols)
    return failure();

  SmallVector<TypedAttr> props;
  for (TraitSymbolAttr traitSym : *traitSymbols) {
    auto conformOp = cast_or_null<ConformanceOp>(
        traitTableOp.lookupConformance(evaluator, traitSym));

    if (!conformOp)
      return {SIMDAttr::getScalarBool(getContext(), false)};

    auto prop = evaluator.replace(
        getCanonicalAttr(conformOp.getConstraint().getProposition()));
    // A pending dependency must be retried before building the conjunction.
    if (!prop)
      return TypedAttr();
    props.push_back(prop);
  }
  if (props.empty())
    return {SIMDAttr::getScalarBool(getContext(), true)};

  return {ParamOperatorAttr::get(POC::And, props)};
}

LogicalResult
TypeConformsToTraitAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                                TypedAttr typeValue, TypedAttr /*traitType*/) {
  // Two cases, either an abstract type list, or a single concrete type value.
  // TODO: how do we verify that typeValue is a type expression here in KGEN
  // dialect?
  return success();
}

//===----------------------------------------------------------------------===//
// FnTypeIsCABIAttr
//===----------------------------------------------------------------------===//

FnTypeIsCABIAttr FnTypeIsCABIAttr::get(MLIRContext *ctx, TypedAttr typeValue) {
  return Base::get(ctx, typeValue, getResultType(ctx));
}

//===----------------------------------------------------------------------===//
// TraitSymbolAttr
//===----------------------------------------------------------------------===//

bool TraitSymbolAttr::isFullyResolved() const {
  return llvm::all_of(getParamValues(), [](TypedAttr paramValue) {
    return ParameterAttr::isSimpleConstant(paramValue);
  });
}

//===----------------------------------------------------------------------===//
// GetWitnessAttr
//===----------------------------------------------------------------------===//

bool GetWitnessAttr::isConstant() const { return false; }

LogicalResult
GetWitnessAttr::printDisplayValue(AsmPrinter &p,
                                  KGENParamPrinter &printer) const {
  p << "#kgen.get_witness<";
  printer.printTypeParamValue(p, getTypeValue());
  p << ", ";
  printer.printTraitSymbol(p, getTraitSymbol());
  p << ", " << getWitnessName() << '>';
  return success();
}

GetWitnessAttr GetWitnessAttr::get(MLIRContext *ctx, TypedAttr typeValue,
                                   TraitSymbolAttr traitSymbol,
                                   StringAttr witnessName, Type type) {
  // Witness lookup is keyed by underlying type identity; upcast/downcast only
  // adjust trait-view sugar. Strip them here so get_witness matches across
  // refined vs unrefined type values (same as prior isImplicationProven
  // replacer).
  typeValue = UpcastAttr::strip(typeValue);
  typeValue = DowncastAttr::strip(typeValue);
  return Base::get(ctx, typeValue, traitSymbol, witnessName, type);
}

TypedAttr GetWitnessAttr::getTypeRefIfResolved() {
  return getTypeRefForTypeValueIfResolved(getTypeValue());
}

FailureOr<TypedAttr>
GetWitnessAttr::simplify(ConformanceOp witnessTable,
                         ParameterEvaluator *evaluator) const {
  SmallVector<WitnessOp, 2> witnessOps;
  // FIXME(MOCO-4167): During lower-lit, we might need to recognize both the
  // original (in `lit`) and the duplicated (in `kgen`) witness entries.
  for (WitnessOp entry : witnessTable.getOps<WitnessOp>()) {
    std::string witnessName = getWitnessName().getValue().str();
    if (entry.getName() == witnessName ||
        entry.getName() == witnessName + ".#lit#")
      witnessOps.push_back(entry);
  }

  for (auto entry : witnessOps) {
    Type entryType = entry.getValue().getType();
    if (evaluator) {
      entryType = evaluator->getReboundType(entryType);
      // If the type is not resolved, evaluation was skipped by the evaluator
      // due to a blocking dependency. Also return an empty attribute to skip
      // this evaluation too.
      if (!entryType)
        return TypedAttr();
    }

    if (!isEqualCanon(entryType, getType()))
      continue;

    auto value = evaluator ? evaluator->getReboundAttribute(entry.getValue())
                           : entry.getValue();
    if (!value)
      return TypedAttr();
    // Realign sugar if needed.
    return ParamOperatorAttr::getRebind(value, getType());
  }

  return failure();
}

//===----------------------------------------------------------------------===//
// GetLinkageNameAttr
//===----------------------------------------------------------------------===//

bool GetLinkageNameAttr::isConstant() const { return false; }

//===----------------------------------------------------------------------===//
// LinkageNameAttr
//===----------------------------------------------------------------------===//

bool LinkageNameAttr::isConstant() const { return false; }

LinkageNameAttr LinkageNameAttr::get(MLIRContext *ctx, StringRef name,
                                     bool mangle) {
  return get(StringAttr::get(name, StringType::get(ctx)), mangle);
}

LogicalResult GetLinkageNameAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError, TypedAttr target,
    TypedAttr func, Type type) {
  if (!::isa<TargetType>(target.getType()))
    return emitError() << "target operand must be of `!kgen.target` type";
  return success();
}

//===----------------------------------------------------------------------===//
// GetSourceNameAttr
//===----------------------------------------------------------------------===//

bool GetSourceNameAttr::isConstant() const { return false; }

//===----------------------------------------------------------------------===//
// GetFunctionParameterCountAttr
//===----------------------------------------------------------------------===//

bool GetFunctionParameterCountAttr::isConstant() const { return false; }

//===----------------------------------------------------------------------===//
// GetFunctionParameterNamesAttr
//===----------------------------------------------------------------------===//

bool GetFunctionParameterNamesAttr::isConstant() const { return false; }

//===----------------------------------------------------------------------===//
// GetFunctionIsRaisingAttr
//===----------------------------------------------------------------------===//

bool GetFunctionIsRaisingAttr::isConstant() const { return false; }

//===----------------------------------------------------------------------===//
// CompileAssemblyAttr
//===----------------------------------------------------------------------===//

bool CompileAssemblyAttr::isConstant() const { return false; }

LogicalResult CompileAssemblyAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError, TypedAttr target,
    TypedAttr emissionKind, TypedAttr emissionOptions, BoolAttr propagateError,
    TypedAttr func, Type type) {
  if (!::isa<TargetType>(target.getType()))
    return emitError() << "target operand must be of `!kgen.target` type";

  if (!::isa<IndexType>(emissionKind.getType()))
    return emitError() << "emissionKind operand should have index type";
  if (auto emissionIntAttr = ::dyn_cast<IntegerAttr>(emissionKind)) {
    if (!::isa<EmitAsAttr>(emissionIntAttr)) {
      return emitError() << "emissionKind operand should evaluate to either "
                            "'asm', 'llvm', 'llvm-opt', 'object', "
                            "'llvm-bitcode', or 'llvm-opt-bitcode'";
    }
  }

  if (!::isa<StringType>(emissionOptions.getType())) {
    return emitError()
           << "emissionOptions operand must be of `!kgen.string` type";
  }

  return success();
}

//===----------------------------------------------------------------------===//
// GetTypeNameAttr
//===----------------------------------------------------------------------===//

bool GetTypeNameAttr::isConstant() const { return false; }

//===----------------------------------------------------------------------===//
// StructFieldTypesAttr
//===----------------------------------------------------------------------===//

bool StructFieldTypesAttr::isConstant() const { return false; }

//===----------------------------------------------------------------------===//
// StructFieldNamesAttr
//===----------------------------------------------------------------------===//

bool StructFieldNamesAttr::isConstant() const { return false; }

//===----------------------------------------------------------------------===//
// Annotation-related attrs.
//===----------------------------------------------------------------------===//

LogicalResult
AnnotationAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                       TypedAttr value, TypedAttr typeValue) {
  if (!isEqualCanon(value.getType(), ParamType::get(typeValue)))
    return emitError() << "annotation value has type " << value.getType()
                       << " but its type value describes "
                       << ParamType::get(typeValue);
  return success();
}

Type GetNumAnnotationsAttr::getType() const {
  return SIMDType::get(getContext(), 1, KGENDType(KGENDType::index));
}

Type GetAnnotationValueAttr::getType() const {
  return ParamType::get(GetAnnotationTypeAttr::get(
      getContext(), getMetaType(), getStructTypeValue(), getIndex(),
      getFieldIndex()));
}

bool GetNumAnnotationsAttr::isConstant() const { return false; }
bool GetAnnotationTypeAttr::isConstant() const { return false; }
bool GetAnnotationValueAttr::isConstant() const { return false; }

//===----------------------------------------------------------------------===//
// StructFieldIndexByNameAttr
//===----------------------------------------------------------------------===//

bool StructFieldIndexByNameAttr::isConstant() const { return false; }

//===----------------------------------------------------------------------===//
// StructFieldTypeByNameAttr
//===----------------------------------------------------------------------===//

bool StructFieldTypeByNameAttr::isConstant() const { return false; }

// Neither query is constant until the evaluation context can find the struct
// declaration, even when the type and index are already concrete.
bool StructFieldDefaultAttr::isConstant() const { return false; }

bool StructFieldHasDefaultAttr::isConstant() const { return false; }

//===----------------------------------------------------------------------===//
// StructFieldOffsetByIndexAttr
//===----------------------------------------------------------------------===//

Type StructFieldOffsetByIndexAttr::getType() const {
  return IndexType::get(getContext());
}

bool StructFieldOffsetByIndexAttr::isConstant() const { return false; }

LogicalResult StructFieldOffsetByIndexAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
    TypedAttr typeValue, TypedAttr fieldIndex, TypedAttr target) {
  // Only verify target type - fieldIndex type is checked during evaluation
  // since it may be a Mojo Int that gets converted to index.
  if (!::isa<TargetType>(target.getType()))
    return emitError() << "target operand must be of `!kgen.target` type";
  return success();
}

//===----------------------------------------------------------------------===//
// StructFieldOffsetByNameAttr
//===----------------------------------------------------------------------===//

Type StructFieldOffsetByNameAttr::getType() const {
  return IndexType::get(getContext());
}

bool StructFieldOffsetByNameAttr::isConstant() const { return false; }

LogicalResult StructFieldOffsetByNameAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
    TypedAttr typeValue, TypedAttr fieldName, TypedAttr target) {
  // Only verify target type - fieldName type is checked during evaluation
  // since it may be a Mojo StringLiteral that gets converted to kgen.string.
  if (!::isa<TargetType>(target.getType()))
    return emitError() << "target operand must be of `!kgen.target` type";
  return success();
}

//===----------------------------------------------------------------------===//
// GetBaseTypeNameAttr
//===----------------------------------------------------------------------===//

Type GetBaseTypeNameAttr::getType() const {
  return StringType::get(getContext());
}

bool GetBaseTypeNameAttr::isConstant() const { return false; }

//===----------------------------------------------------------------------===//
// ParamsBindingArrayAttr
//===----------------------------------------------------------------------===//

ParamsBindingArrayAttr
ParamsBindingArrayAttr::get(MLIRContext *context, size_t numParams,
                            ArrayRef<TypedAttr> paramValues) {
  assert(paramValues.size() <= numParams &&
         "more parameter values than generator inputs");
  // Missing trailing values are unbound.
  SmallVector<TypedAttr> boundValues;
  SmallVector<bool> boundBits(numParams, false);
  for (auto [idx, value] : llvm::enumerate(paramValues)) {
    if (!value)
      continue;
    boundBits[idx] = true;
    boundValues.push_back(value);
  }
  return get(context, Builder(context).getDenseBoolArrayAttr(boundBits),
             boundValues);
}

SmallVector<TypedAttr> ParamsBindingArrayAttr::getDenseBindingArray() const {
  SmallVector<TypedAttr> result;
  result.reserve(size());
  const TypedAttr *next = getBoundValues().begin();
  for (bool isBound : getBoundMask().asArrayRef())
    result.push_back(isBound ? *next++ : TypedAttr());
  return result;
}

LogicalResult
ParamsBindingArrayAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                               DenseBoolArrayAttr boundMask,
                               ArrayRef<TypedAttr> boundValues) {
  if (!boundMask)
    return emitError() << "bound mask must be non-null";
  if (llvm::is_contained(boundValues, TypedAttr()))
    return emitError() << "bound values must be non-null";
  size_t numBound = llvm::count(boundMask.asArrayRef(), true);
  if (numBound != boundValues.size())
    return emitError() << "bound mask sets " << numBound << " inputs but has "
                       << boundValues.size() << " bound values";
  return success();
}

//===----------------------------------------------------------------------===//
// BindParamsAttr
//===----------------------------------------------------------------------===//

/// Fill the unbound inputs of `prevBindings` in order with `newBindings`,
/// which has one entry per unbound input of `prevBindings`. An input that
/// `newBindings` leaves unbound stays unbound.
static ParamsBindingArrayAttr
mergeParamBindings(MLIRContext *context, ParamsBindingArrayAttr prevBindings,
                   ParamsBindingArrayAttr newBindings) {
  ArrayRef<bool> prevMask = prevBindings.getBoundMask().asArrayRef();
  ArrayRef<bool> newMask = newBindings.getBoundMask().asArrayRef();
  assert(newMask.size() == static_cast<size_t>(llvm::count(prevMask, false)) &&
         "new bindings must have one entry per unbound input");

  SmallVector<bool> mergedMask;
  SmallVector<TypedAttr> mergedValues;
  mergedMask.reserve(prevMask.size());
  auto prevValue = prevBindings.getBoundValues().begin();
  auto newValue = newBindings.getBoundValues().begin();
  auto newBit = newMask.begin();
  for (bool prevBound : prevMask) {
    bool bound = prevBound || *newBit++;
    mergedMask.push_back(bound);
    if (prevBound)
      mergedValues.push_back(*prevValue++);
    else if (bound)
      mergedValues.push_back(*newValue++);
  }
  return ParamsBindingArrayAttr::get(
      context, Builder(context).getDenseBoolArrayAttr(mergedMask),
      mergedValues);
}

/// Merge an outer residual-indexed discharge mask into an inner
/// original-indexed discharge mask.
static DenseBoolArrayAttr mergeDischargedConstraints(
    MLIRContext *context, DenseBoolArrayAttr innerOriginalMask,
    DenseBoolArrayAttr outerResidualMask, size_t origBodyCount) {
  assert((!innerOriginalMask ||
          static_cast<size_t>(innerOriginalMask.size()) == origBodyCount) &&
         "inner discharge mask must be original-indexed");

  SmallVector<bool> merged(origBodyCount, false);
  size_t numDischarged = 0;
  if (innerOriginalMask) {
    for (auto [idx, value] : llvm::enumerate(innerOriginalMask.asArrayRef())) {
      merged[idx] = value;
      numDischarged += value;
    }
  }

  size_t residualCount = origBodyCount - numDischarged;
  assert((!outerResidualMask ||
          static_cast<size_t>(outerResidualMask.size()) == residualCount) &&
         "outer discharge mask must be residual-indexed");

  size_t residualIdx = 0;
  for (size_t origIdx = 0; origIdx != origBodyCount; ++origIdx) {
    if (merged[origIdx])
      continue;
    if (outerResidualMask && outerResidualMask[residualIdx])
      merged[origIdx] = true;
    ++residualIdx;
  }
  assert(residualIdx == residualCount &&
         "residual walk must consume every surviving constraint");
  return Builder(context).getDenseBoolArrayAttr(merged);
}

BindParamsAttr BindParamsAttr::getFromBytecode(TypedAttr generator,
                                               ParamsBindingArrayAttr params,
                                               DenseBoolArrayAttr discharged,
                                               Type type) {
  return Base::get(generator.getContext(), generator, params, discharged, type);
}

Attribute BindParamsAttr::parse(AsmParser &p, Type type) {
  llvm::SMLoc loc = p.getCurrentLocation();
  TypedAttr generator;
  ParamsBindingArrayAttr params;
  DenseBoolArrayAttr discharged;
  if (p.parseLess() || parseBindParams(p, generator, params, discharged) ||
      p.parseGreater())
    return {};
  if (failed(verify([&] { return p.emitError(loc); }, generator, params,
                    discharged, type)))
    return {};
  return get(p.getContext(), generator, params, discharged, type);
}

void BindParamsAttr::print(AsmPrinter &p) const {
  p << "<";
  printBindParams(p, getGenerator(), getParams(), getDischarged());
  p << ">";
}

static bool isEagerlyInstantiatable(GeneratorType generator) {
  // We can not eagerly instantiate a generator that contains a FuncType, since
  // it might contain implicit origins that must be used within a generator.
  return !sugarIsa<FuncType>(generator.getBody()) &&
         !sugarIsa<FuncLiteralType>(generator.getBody());
}

static llvm::BitVector
denseBoolArrayAttrToBitVector(DenseBoolArrayAttr discharged) {
  if (!discharged)
    return {};

  llvm::BitVector mask(discharged.size());
  for (auto [idx, value] : llvm::enumerate(discharged.asArrayRef()))
    if (value)
      mask.set(idx);
  return mask;
}

DenseBoolArrayAttr KGEN::getDenseBoolArrayAttr(MLIRContext *context,
                                               const llvm::BitVector &mask) {
  if (mask.empty() || mask.none())
    return {};

  SmallVector<bool> values;
  values.reserve(mask.size());
  for (size_t idx = 0, end = mask.size(); idx != end; ++idx)
    values.push_back(mask[idx]);
  return Builder(context).getDenseBoolArrayAttr(values);
}

static Type
inferBindParamsResultType(GeneratorType genType, ParamsBindingArrayAttr params,
                          DenseBoolArrayAttr discharged,
                          ParameterEvaluationContext *evaluationContext) {
  assert(params.size() == genType.getInputParamTypes().size() &&
         "params must cover every generator input");

  // Binding no parameters and discharging no constraints is a no-op: the
  // specialized generator is the generator itself.
  GeneratorType specializedType;
  if (params.getBoundValues().empty() && (!discharged || discharged.empty())) {
    specializedType = genType;
  } else {
    llvm::BitVector dischargedBodyConstraints =
        denseBoolArrayAttrToBitVector(discharged);
    std::optional<PartiallySpecializedInputParams> specializationOpt =
        PartiallySpecializedInputParams::from(
            genType.getInputParamTypes(), params, evaluationContext,
            /*emitErrorFn=*/{}, dischargedBodyConstraints);
    assert(specializationOpt && "Failed to specialize generator");
    specializedType =
        genType.getSpecializedGenerator(*specializationOpt, /*emitErrorFn=*/{});
    assert(specializedType && "Failed to specialize generator");
  }

  // By back-compat, we never eliminate the empty generator type wrapper on
  // func types. This should eventually be made consistent with other types.
  PogListAttr metadata = specializedType.getParamListAttrs();
  bool hasBodyConstraints = metadata && !metadata.getBodyConstraints().empty();
  bool canEagerInstantiate = specializedType.isFullyBound() &&
                             !hasBodyConstraints &&
                             isEagerlyInstantiatable(specializedType);
  if (canEagerInstantiate) {
    IndexDepthAdjuster adjuster(-1);
    return adjuster.replace(specializedType.getBody());
  }
  return specializedType;
}

/// Returns true if the result of `bindParams` is a partially specialized
/// version of its body generator (in contrast to a nested generator).
static bool isCurriedBinding(BindParamsAttr bindParams) {
  auto genType = sugarCast<GeneratorType>(bindParams.getGenerator().getType());
  if (!bindParams.getParams().isFullyBound())
    return true;

  PogListAttr metadata = genType.getParamListAttrs();
  size_t numConstraints = metadata ? metadata.getBodyConstraints().size() : 0;
  DenseBoolArrayAttr discharged = bindParams.getDischarged();
  size_t numDischarged =
      discharged ? llvm::count(discharged.asArrayRef(), true) : 0;
  return numDischarged != numConstraints || !isEagerlyInstantiatable(genType);
}

Type BindParamsAttr::inferResultType(
    GeneratorType genType, ParamsBindingArrayAttr params,
    DenseBoolArrayAttr discharged,
    ParameterEvaluationContext *evaluationContext) {
  return inferBindParamsResultType(genType, params, discharged,
                                   evaluationContext);
}

Type BindParamsAttr::inferResultType(
    GeneratorType genType, ParamsBindingArrayAttr params,
    ParameterEvaluationContext *evaluationContext) {
  return inferResultType(genType, params, /*discharged=*/{}, evaluationContext);
}

/// Strips top-level sugar, including rebinds between canonically equal types,
/// which canonicalization would remove. The result may differ from `value` in
/// type sugar, so it is only suitable for deciding whether a fold applies.
static TypedAttr stripSugarAndSugarRebinds(TypedAttr value) {
  while (true) {
    value = SugarAttr::strip(value);
    if (!isSugarOnlyRebind(value))
      return value;
    value = cast<ParamOperatorAttr>(value).getOperand(0);
  }
}

TypedAttr BindParamsAttr::get(MLIRContext *context, TypedAttr generator,
                              ParamsBindingArrayAttr params,
                              DenseBoolArrayAttr discharged, Type resultType,
                              ParameterEvaluationContext *evaluationContext) {
  auto genType = sugarCast<GeneratorType>(generator.getType());
  assert(params.size() == genType.getInputParamTypes().size() &&
         "params must cover every generator input");
  Type type = resultType ? resultType
                         : inferBindParamsResultType(
                               genType, params, discharged, evaluationContext);

  // No bindings to apply: the generator already has the requested type.
  if (params.getBoundValues().empty() && (!discharged || discharged.empty()) &&
      isEqualCanon(generator.getType(), type))
    return generator;

  // Look through sugar so the fold decision here agrees with the one made on
  // the canonical form, which may run without an evaluation context. Results
  // are rebound to `type` to restore the requested sugar.
  TypedAttr strippedGenerator = stripSugarAndSugarRebinds(generator);

  // If the generator is a curried BindParamsAttr, flatten the new bindings into
  // the existing ones. A non-curried one has instantiated its body, so the
  // new bindings belong to that body instead.
  auto bindParams = dyn_cast<BindParamsAttr>(strippedGenerator);
  if (bindParams && isCurriedBinding(bindParams)) {
    ParamsBindingArrayAttr mergedParams =
        mergeParamBindings(context, bindParams.getParams(), params);
    DenseBoolArrayAttr innerMask = bindParams.getDischarged();
    DenseBoolArrayAttr mergedMask;
    if (innerMask || discharged) {
      auto innerGenType =
          sugarCast<GeneratorType>(bindParams.getGenerator().getType());
      PogListAttr metadata = innerGenType.getParamListAttrs();
      size_t origBodyCount =
          metadata ? metadata.getBodyConstraints().size() : 0;
      mergedMask = mergeDischargedConstraints(generator.getContext(), innerMask,
                                              discharged, origBodyCount);
    }
    TypedAttr flattened =
        BindParamsAttr::get(bindParams.getContext(), bindParams.getGenerator(),
                            mergedParams, mergedMask, type, evaluationContext);
    if (!flattened)
      return {};
    assert(isEqualCanon(flattened.getType(), type) &&
           "bind_params simplification must preserve the requested type");
    return ParamOperatorAttr::getRebind(flattened, type);
  }

  // If the generator is a GeneratorAttr, specialize it directly. A null nested
  // evaluation propagates upwards as a null result.
  if (auto genAttr = dyn_cast<GeneratorAttr>(strippedGenerator)) {
    // TODO: We allow `FuncSymbolGenerator` without eval context since graph
    // compiler is relying on this.
    assert(
        (evaluationContext || FuncSymbolGenerator::dynCast(genAttr)) &&
        "A foldable BindParamsAttr must be created with an evaluation context");
    llvm::BitVector dischargedBodyConstraints =
        denseBoolArrayAttrToBitVector(discharged);
    std::optional<PartiallySpecializedInputParams> specializationOpt =
        PartiallySpecializedInputParams::from(
            genAttr.getInputParamTypes(), params, evaluationContext,
            /*emitErrorFn=*/{}, dischargedBodyConstraints);
    if (!specializationOpt)
      return {};
    GeneratorAttr specializedGenerator =
        genAttr.getSpecializedGenerator(*specializationOpt);
    if (!specializedGenerator)
      return {};

    if (isEqualCanon(specializedGenerator.getType(), type))
      return ParamOperatorAttr::getRebind(specializedGenerator, type);

    if (specializedGenerator.isFullyBound()) {
      TypedAttr instantiatedValue = specializedGenerator.getInstantiatedValue();
      if (instantiatedValue && isEqualCanon(instantiatedValue.getType(), type))
        return ParamOperatorAttr::getRebind(instantiatedValue, type);
    }

    llvm_unreachable("requested bind_params type is inconsistent with the "
                     "specialized generator");
  }

  // No simplification applies. Build the BindParamsAttr directly.
  return Base::get(generator.getContext(), generator, params, discharged, type);
}

TypedAttr BindParamsAttr::get(MLIRContext *context, TypedAttr generator,
                              ArrayRef<TypedAttr> paramValues,
                              DenseBoolArrayAttr discharged,
                              ParameterEvaluationContext *evaluationContext) {
  auto params = ParamsBindingArrayAttr::get(
      context,
      sugarCast<GeneratorType>(generator.getType()).getInputParamTypes().size(),
      paramValues);
  return get(context, generator, params, discharged, /*resultType=*/{},
             evaluationContext);
}

TypedAttr BindParamsAttr::get(MLIRContext *context, TypedAttr generator,
                              ArrayRef<TypedAttr> paramValues,
                              ParameterEvaluationContext *evaluationContext) {
  return get(context, generator, paramValues, /*discharged=*/{},
             evaluationContext);
}

TypedAttr
BindParamsAttr::getChecked(function_ref<InFlightDiagnostic()> emitError,
                           MLIRContext *context, TypedAttr generator,
                           ParamsBindingArrayAttr params,
                           DenseBoolArrayAttr discharged, Type resultType,
                           ParameterEvaluationContext *evaluationContext) {
  if (failed(verify(emitError, generator, params, discharged, resultType)))
    return {};
  return get(context, generator, params, discharged, resultType,
             evaluationContext);
}

bool BindParamsAttr::isConstant() const { return false; }

/// Verify that `generator` has a generator type, and that `discharged` matches
/// its body constraints.
static LogicalResult
verifyGeneratorAndDischarged(function_ref<InFlightDiagnostic()> emitError,
                             TypedAttr generator,
                             DenseBoolArrayAttr discharged) {
  auto genType = sugarDynCast<GeneratorType>(generator.getType());
  if (!genType)
    return emitError()
           << "bind_params generator operand must have a GeneratorType, got "
           << generator.getType();

  if (!discharged || discharged.empty())
    return success();

  PogListAttr genMetadata = genType.getParamListAttrs();
  size_t origBodyCount =
      genMetadata ? genMetadata.getBodyConstraints().size() : 0;
  size_t dischargedSize = static_cast<size_t>(discharged.size());
  if (dischargedSize != origBodyCount)
    return emitError() << "bind_params discharged mask has size "
                       << dischargedSize << " but the generator has "
                       << origBodyCount
                       << (origBodyCount == 1 ? " body constraint"
                                              : " body constraints");

  // It is possible that the parameter values do not have identical types as
  // what the generator type expects. This happens for example during
  // LiftAndFoldApply, where we may lift an apply from the operand, but not from
  // its type due to us not lifting apply operators out of generator types.
  // We will have to rely on post-elaboration verification to catch these.
  return success();
}

LogicalResult
BindParamsAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                       TypedAttr generator, ParamsBindingArrayAttr params,
                       DenseBoolArrayAttr discharged, Type type) {
  if (failed(verifyGeneratorAndDischarged(emitError, generator, discharged)))
    return failure();
  size_t numInputs =
      sugarCast<GeneratorType>(generator.getType()).getInputParamTypes().size();
  if (params.size() != numInputs)
    return emitError() << "bind_params binds " << params.size()
                       << " parameters but the generator has " << numInputs
                       << " inputs";
  return success();
}

//===----------------------------------------------------------------------===//
// TypeGeneratorRefAttr
//===----------------------------------------------------------------------===//

/// Generator references are not constant. Must be evaluated into an instance
/// reference (during elaboration).
bool TypeGeneratorRefAttr::isConstant() const { return false; }

LogicalResult TypeGeneratorRefAttr::verifySymbolUses(
    SymTabEvaluationContext &evaluationContext, Location loc) const {
  VerboseCompilerTimeTraceScope traceScope(
      "TypeGeneratorRefAttr::verifySymbolUses");

  Operation *module = evaluationContext.module;
  mlir::LockedSymbolTableCollection &symtab = evaluationContext.symtab;

  // The leaf symbol is expected to only refer to a struct generator now.
  SymbolRefAttr symbol = getSymbol();
  StructGeneratorOp structGen;
  {
    VerboseCompilerTimeTraceScope traceScope("lookupSymbolIn");
    // TODO(MOCO-1360): Implement ExternStructGeneratorOp to support graph
    // compiler "forward decls".
    if (!(structGen = symtab.lookupSymbolIn<StructGeneratorOp>(module, symbol)))
      return success();
  }

  ParameterEvaluator evaluator;
  evaluator.setEvaluationContext(&evaluationContext);
  SmallVector<ParamDeclAttr> remappedParamDecls;
  for (auto [decl, value] :
       llvm::zip(structGen.getInputParams(), getParamValues())) {
    remappedParamDecls.push_back(ParamDeclAttr::get(
        decl.getName(), evaluator.getReboundType(decl.getType())));
    evaluator.setDeclBinding(decl.getName(), value);
    evaluator.appendIndexBinding(value);
  }

  // Check parameter types.
  if (failed(verifyParamDeclsMatch("input parameter",
                                   "!kgen.struct.generator symbol use",
                                   getParamValues(), loc, structGen.getName(),
                                   remappedParamDecls, structGen.getLoc())))
    return failure();

  // Check result type. Most likely it's not parameterized.
  Type specializedType = evaluator.getReboundType(structGen.getMetaType());
  if (!isEqualCanon(getType(), specializedType)) {
    return emitError(loc) << " result type mismatch. Reference has type "
                          << getType() << ", symbol has specialized type "
                          << specializedType;
  }

  return success();
}

//===----------------------------------------------------------------------===//
// TypeInstanceRefAttr
//===----------------------------------------------------------------------===//

/// This symbol is a constant its bindings are constants.
bool TypeInstanceRefAttr::isConstant() const { return true; }

//===----------------------------------------------------------------------===//
// TraitInstanceRefAttr
//===----------------------------------------------------------------------===//

/// This symbol is a constant its bindings are constants.
bool TraitInstanceRefAttr::isConstant() const { return true; }

//===----------------------------------------------------------------------===//
// DTypeConstantAttr
//===----------------------------------------------------------------------===//

Type DTypeConstantAttr::getType() const { return DTypeType::get(getContext()); }

bool DTypeConstantAttr::isConvertibleTo(Type type) {
  KGENDType dtype = getDType();

  // Bool can only be `i1`.
  if (dtype.isBool())
    return type.isSignlessInteger(1);

  // Index DType can only be the mlir `index` type.
  if (dtype.isIndex() || dtype.isUIndex())
    return type.isIndex();

  // Integer dtypes can be converted to MLIR integers of the same width and
  // un-opposing signedness; signed integer dtypes can be converted to signless
  // and signed MLIR integer types but not unsigned.
  if (dtype.isInt()) {
    auto intType = sugarDynCast<IntegerType>(type);
    if (!intType || intType.getWidth() != dtype.getWidthInBits())
      return false;
    return intType.isSignless() || intType.isSigned() == dtype.isSInt();
  }

  // Floating point dtypes can be converted to equivalent MLIR float types.
  if (dtype.isFloat()) {
    if (auto fpType = sugarDynCast<FloatType>(type))
      return areEquivalentFloatTypes(dtype, fpType);
    return false;
  }

  return false;
}

bool DTypeConstantAttr::isConvertibleFrom(Type type) {
  KGENDType dtype = getDType();

  if (dtype.isBool())
    return ::isa<IntegerType>(type);

  // Signless integers cannot be converted.
  if (type.isSignlessInteger() && !dtype.isIndex() && !dtype.isUIndex())
    return false;

  // Index dtypes can be converted if the type is an IndexType.
  if ((dtype.isIndex() || dtype.isUIndex()) && ::isa<IndexType>(type))
    return true;

  if (auto intType = sugarDynCast<IntegerType>(type)) {
    if (dtype.isIndex() || dtype.isUIndex())
      return true;
    // Integers can be converted to dtypes of the same width and signedness.
    if (dtype.isInt() && dtype.getWidthInBits() == intType.getWidth() &&
        dtype.isSInt() == intType.isSigned())
      return true;
    // Otherwise, we risk losing bits, so we conservatively disallow.
    return false;
  }

  // Floating point types can be converted to equivalent dtypes.
  if (auto fpType = ::dyn_cast<FloatType>(type))
    return dtype.isFloat() && areEquivalentFloatTypes(dtype, fpType);

  return false;
}

/// Always a constant by definition.
bool DTypeConstantAttr::isConstant() const { return true; }

/// Sort by dtype value.
bool DTypeConstantAttr::isLessThan(Attribute rhs) const {
  auto dtype = ::cast<DTypeConstantAttr>(rhs);
  return getDType().getValue() < dtype.getDType().getValue();
}

//===----------------------------------------------------------------------===//
// Function symbol helpers
//===----------------------------------------------------------------------===//

static FuncTypeGeneratorType
getSymbolSignature(FuncInterface func, ArrayRef<Operation *> symbolOps) {
  if (symbolOps.size() == 1)
    return func.getFuncTypeGenerator();

  // Collect the contextual parameter values.
  SmallVector<ParamDeclAttr> paramDecls;
  for (Operation *op : llvm::drop_end(symbolOps))
    llvm::append_range(paramDecls, ::cast<DeclInterface>(op).getInputParams());

  IndexRefRemapper remapper(paramDecls, paramDecls.size());
  FuncTypeGeneratorType baseSigGen = func.getFuncTypeGenerator();
  FuncType baseSig = baseSigGen.getBody();
  SmallVector<Type> inputParamTypes;
  for (ParamDeclAttr param : paramDecls)
    inputParamTypes.push_back(remapper.replace(param.getType()));
  for (Type type : baseSigGen.getInputParamTypes())
    inputParamTypes.push_back(remapper.replace(type));

  PogListAttr genMetadata = baseSigGen.getParamListAttrs();
  if (genMetadata) {
    SmallVector<StringAttr> paramNames = llvm::map_to_vector(
        paramDecls, [](const ParamDeclAttr &param) { return param.getName(); });
    genMetadata = remapper.replace(genMetadata.prependContextualParamsFromOps(
        paramNames, symbolOps.drop_back()));
  }

  FnMetadataAttrInterface fnMetadata = baseSig.getMetadata();
  if (fnMetadata)
    fnMetadata = remapper.replace(fnMetadata);

  PogListAttr argListAttrs = baseSig.getArgListAttrs();
  if (argListAttrs)
    argListAttrs = cast<PogListAttr>(remapper.replace(argListAttrs));

  return FuncTypeGeneratorType::get(
      inputParamTypes, remapper.replace(baseSig.getValues()),
      baseSig.getArgConventions(), baseSig.getFnEffects(), fnMetadata,
      genMetadata, argListAttrs);
}

//===----------------------------------------------------------------------===//
// FuncPtrBitcastAttr
//===----------------------------------------------------------------------===//

LogicalResult
FuncPtrBitcastAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                           FuncSymbolAttr callee, FuncTypeGeneratorType type) {
  // The callee is already instantiated, so only its function type body may be
  // re-presented.
  if (!type.isFullyBound())
    return emitError()
           << "func_ptr_bitcast must only change the function type body";
  return success();
}

SymbolRefAttr FuncPtrBitcastAttr::getSymbol() const {
  return getCallee().getSymbol();
}

ArrayRef<TypedAttr> FuncPtrBitcastAttr::getParamValues() const {
  return getCallee().getParamValues();
}

bool FuncPtrBitcastAttr::isConstant() const {
  return llvm::all_of(getParamValues(), ParameterAttr::isSimpleConstant) &&
         getCallee().isConstant();
}

ParseResult parseFuncPtrBitcastCallee(AsmParser &p, FuncSymbolAttr &callee) {
  Attribute attr;
  if (p.parseAttribute(attr))
    return failure();
  callee = dyn_cast<FuncSymbolAttr>(attr);
  if (!callee)
    return p.emitError(p.getCurrentLocation(), "expected function symbol");
  return success();
}

void printFuncPtrBitcastCallee(AsmPrinter &p, FuncSymbolAttr callee) {
  p.printAttribute(callee);
}

//===----------------------------------------------------------------------===//
// FuncSymbolAttr
//===----------------------------------------------------------------------===//

/// This symbol is a constant its bindings are constants.
bool FuncSymbolAttr::isConstant() const {
  return !isParameterizedType(getType());
}

LogicalResult
FuncSymbolAttr::verifySymbolUses(SymTabEvaluationContext &evaluationContext,
                                 Location loc) const {
  VerboseCompilerTimeTraceScope traceScope("FuncSymbolAttr::verifySymbolUses");

  Operation *module = evaluationContext.module;
  mlir::LockedSymbolTableCollection &symtab = evaluationContext.symtab;

  // Build the signature of the referenced symbol.
  SymbolRefAttr symbol = getSymbol();
  SmallVector<Operation *> symbolOps;
  {
    VerboseCompilerTimeTraceScope traceScope("lookupSymbolIn");
    if (failed(symtab.lookupSymbolIn(module, symbol, symbolOps)))
      return emitError(loc)
             << symbol << " does not reference a KGEN declaration";
  }

  // The leaf symbol must refer to a function.
  auto func = ::dyn_cast<FuncInterface>(symbolOps.back());
  if (!func)
    return emitError(loc) << symbol << " does not reference a KGEN function";

  // Everything else must be a declaration.
  for (Operation *op : llvm::drop_end(symbolOps)) {
    if (!::isa<DeclInterface>(op)) {
      return emitError(loc)
             << "symbol @" << ::cast<mlir::SymbolOpInterface>(op).getName()
             << " does not reference a KGEN declaration";
    }
  }

  struct UnboundIdxRefRemapper
      : public IndexParameterReplacer<UnboundIdxRefRemapper> {
    using Base = IndexParameterReplacer<UnboundIdxRefRemapper>;
    UnboundIdxRefRemapper() = default;

    Attribute tryReplace(Attribute attr, size_t depth) {
      if (auto indexRef = dyn_cast<ParamIndexRefAttr>(attr)) {
        if (indexRef.getDepth() < depth)
          return nullptr;
        // This is a escaped ref. bind it!
        Type mappedType = Base::replace(indexRef.getType());
        return ParamDeclRefAttr::get("#" + std::to_string(indexRef.getIndex()),
                                     mappedType);
      }
      auto ref = dyn_cast<IndexRefAttrInterface>(attr);
      if (!ref || ref.getDepth() <= depth)
        return nullptr;
      Type mappedType = Base::replace(cast<TypedAttr>(attr).getType());
      return ParamDeclRefAttr::get("#origin" + std::to_string(ref.getIndex()),
                                   mappedType);
    }
    Type tryReplace(Type t, size_t) { return {}; }
  };

  // The function symbol attr itself might be the body of an generator, bind any
  // existing free parameters here otherwise `getSpecializedGenerator` won't be
  // able to handle free reference correctly.
  UnboundIdxRefRemapper remapper;
  SmallVector<TypedAttr> boundParams = remapper.replace(getParamValues());
  auto declSignature =
      getSymbolSignature(func, symbolOps)
          .getSpecializedGenerator(
              ParamsBindingArrayAttr::get(getContext(), boundParams),
              &evaluationContext, [&] { return emitError(loc); });

  if (!declSignature)
    return failure();

  auto useSignature = FuncTypeGeneratorType::get(
      /*inputParamTypes=*/{}, remapper.replace(getType()), /*genMetadata=*/{});
  return verifyDeclSignaturesMatch("symbol use", useSignature, loc,
                                   symbol.getLeafReference(), declSignature,
                                   func->getLoc());
}

//===----------------------------------------------------------------------===//
// GeneratorAttr
//===----------------------------------------------------------------------===//

// Custom assembly format implementation for GeneratorAttr
::mlir::Attribute GeneratorAttr::parse(::mlir::AsmParser &odsParser,
                                       ::mlir::Type odsType) {
  TypedAttr body;
  GeneratorType genType = ::cast<GeneratorType>(odsType);
  if (odsParser.parseLess() ||
      parseParamValue(odsParser, body, genType.getBody()) ||
      odsParser.parseGreater())
    return {};
  return GeneratorAttr::get(genType.getInputParamTypes(), body,
                            genType.getParamListAttrs());
}

void GeneratorAttr::print(::mlir::AsmPrinter &odsPrinter) const {
  odsPrinter << '<';
  printParamValue(odsPrinter, getBody(), getBody().getType());
  odsPrinter << '>';
}

Type GeneratorAttr::getType() const {
  return GeneratorType::get(getInputParamTypes(), getBody().getType(),
                            getMetadata());
}

/// A generator value needs to be instantiated.
bool GeneratorAttr::isConstant() const { return false; }

bool GeneratorAttr::isLessThan(Attribute rhs) const {
  return ParameterAttr::compare(getBody(),
                                ::cast<GeneratorAttr>(rhs).getBody());
}

GeneratorAttr GeneratorAttr::getSpecializedGenerator(
    PartiallySpecializedInputParams &specialization,
    function_ref<InFlightDiagnostic()> emitErrorFn) {
  VerboseCompilerTimeTraceScope traceScope(
      "GeneratorAttr::getSpecializedGenerator");
  TypedAttr newBody =
      cast<TypedAttr>(specialization.evaluator.getReboundAttribute(getBody()));
  // Propagate null back to the caller. This only happens in materialization
  // contexts. It either indicates a failure (in which case errors must have
  // already been emitted to the evaluation context) or an async materialization
  // currently in-progress.
  if (!newBody)
    return {};

  // Create specialized metadata if needed
  PogListAttr genMetadata = getMetadata();
  if (genMetadata) {
    genMetadata = genMetadata.getSpecializedMetadata(
        specialization.evaluator, specialization.boundParams, emitErrorFn,
        specialization.dischargedBodyConstraints);
    if (!genMetadata)
      return {}; // Error already emitted to emitErrorFn.
  }

  return GeneratorAttr::get(newBody.getContext(), newBody,
                            specialization.unboundParamTypes, genMetadata);
}

GeneratorAttr GeneratorAttr::getSpecializedGenerator(
    ParamsBindingArrayAttr paramBindings,
    ParameterEvaluationContext *evaluationContext,
    function_ref<InFlightDiagnostic()> emitErrorFn) {
  if (paramBindings.size() == 0)
    return *this;
  assert(paramBindings.size() == getInputParamTypes().size());
  std::optional<PartiallySpecializedInputParams> specializationOpt =
      PartiallySpecializedInputParams::from(getInputParamTypes(), paramBindings,
                                            evaluationContext, emitErrorFn);
  if (!specializationOpt)
    return {}; // Error already emitted to emitErrorFn.

  return getSpecializedGenerator(*specializationOpt, emitErrorFn);
}

GeneratorAttr GeneratorAttr::getSpecializedGenerator(
    ParamsBindingArrayAttr paramBindings,
    ParameterEvaluationContext *evaluationContext, Location location) {
  return getSpecializedGenerator(
      paramBindings, evaluationContext,
      [&]() -> InFlightDiagnostic { return emitError(location); });
}

TypedAttr GeneratorAttr::getInstantiatedValue() {
  assert(isFullyBound() && "cannot instantiate parameterized body");
  IndexDepthAdjuster adjuster(-1);
  TypedAttr body = adjuster.replace(getBody());
  return body;
}

//===----------------------------------------------------------------------===//
// FuncSymbolGenerator
//===----------------------------------------------------------------------===//

static bool isFuncSymbolGenerator(TypedAttr attr) {
  auto gen = sugarDynCast<GeneratorAttr>(attr);
  return gen && sugarIsa<FuncSymbolAttr>(gen.getBody());
}

FuncSymbolGenerator::FuncSymbolGenerator(TypedAttr attr) {
  assert((!attr || isFuncSymbolGenerator(attr)) &&
         "expected a GeneratorAttr wrapping a FuncSymbolAttr");
  if (attr)
    storage = sugarCast<GeneratorAttr>(attr);
}

FuncSymbolGenerator FuncSymbolGenerator::get(ArrayRef<Type> inputParamTypes,
                                             FuncSymbolAttr funcSymbol,
                                             Attribute metadata) {
  return FuncSymbolGenerator(
      GeneratorAttr::get(inputParamTypes, funcSymbol, metadata));
}

FuncSymbolGenerator FuncSymbolGenerator::get(FuncOp func) {
  FuncTypeGeneratorType type = func.getFuncTypeGenerator();
  assert(type.getInputParamTypes().empty());
  return getParamLess(FlatSymbolRefAttr::get(func.getSymNameAttr()),
                      type.getBody(), type.getParamListAttrs());
}

FuncSymbolGenerator FuncSymbolGenerator::getParamLess(SymbolRefAttr symbol,
                                                      FuncType type,
                                                      Attribute metadata) {
  auto funcSymbol = FuncSymbolAttr::get(symbol, type, /*paramValues=*/{});
  return get(/*inputParamTypes=*/{}, funcSymbol, metadata);
}

FuncSymbolGenerator
FuncSymbolGenerator::getUnbound(SymbolRefAttr symbol,
                                FuncTypeGeneratorType type) {
  // Simply forward the parameters.
  ArrayRef<Type> inputParamTypes = type.getInputParamTypes();
  SmallVector<TypedAttr> bodyValues;
  for (auto [i, paramType] : llvm::enumerate(inputParamTypes))
    bodyValues.push_back(ParamIndexRefAttr::get(i, paramType));

  return get(inputParamTypes,
             FuncSymbolAttr::get(symbol, type.getBody(), bodyValues),
             type.getParamListAttrs());
}

FuncSymbolGenerator
FuncSymbolGenerator::getUnbound(StringAttr name, FuncTypeGeneratorType type) {
  return getUnbound(FlatSymbolRefAttr::get(name), type);
}

FuncSymbolGenerator FuncSymbolGenerator::dynCast(Attribute attr) {
  auto typedAttr = dyn_cast_if_present<TypedAttr>(attr);
  if (!typedAttr)
    return {};
  if (isFuncSymbolGenerator(typedAttr))
    return FuncSymbolGenerator(typedAttr);
  return {};
}

FuncTypeGeneratorType FuncSymbolGenerator::getType() const {
  return ::cast<FuncTypeGeneratorType>(storage.getType());
}

ArrayRef<Type> FuncSymbolGenerator::getInputParamTypes() const {
  return storage.getInputParamTypes();
}

bool FuncSymbolGenerator::isFullyBound() { return storage.isFullyBound(); }

FuncSymbolAttr FuncSymbolGenerator::getFuncSymbol() const {
  return sugarCast<FuncSymbolAttr>(storage.getBody());
}

SymbolRefAttr FuncSymbolGenerator::getSymbol() const {
  return getFuncSymbol().getSymbol();
}

FuncSymbolAttr FuncSymbolGenerator::getInstantiatedFuncSymbol() {
  assert(isFullyBound() && "cannot instantiate a parameterized generator");
  return sugarCast<FuncSymbolAttr>(storage.getInstantiatedValue());
}

FuncType FuncSymbolGenerator::getInstantiatedType() {
  assert(isFullyBound() && "cannot instantiate a parameterized generator");
  return getType().getInstantiatedBody();
}

ArrayRef<TypedAttr> FuncSymbolGenerator::getParamValues() {
  return getInstantiatedFuncSymbol().getParamValues();
}

//===----------------------------------------------------------------------===//
// FnMetadataAttr
//===----------------------------------------------------------------------===//

Attribute FnMetadataAttr::parse(AsmParser &p, Type type) {
  SmallVector<ArgConvention> argConventions;
  auto parseConvention = [&]() -> ParseResult {
    FailureOr<ArgConvention> convention =
        mlir::FieldParser<ArgConvention>::parse(p);
    if (failed(convention))
      return failure();
    argConventions.push_back(*convention);
    return success();
  };
  std::string effectsKeyword;
  if (p.parseLess() ||
      p.parseCommaSeparatedList(AsmParser::Delimiter::Square,
                                parseConvention) ||
      p.parseComma() || p.parseString(&effectsKeyword))
    return {};

  std::optional<impl::FnEffects> effects =
      impl::symbolizeFnEffects(effectsKeyword);
  if (!effects) {
    p.emitError(p.getCurrentLocation(), "invalid function effects: ")
        << effectsKeyword;
    return {};
  }

  // The metadata is dialect-specific and optional.
  FnMetadataAttrInterface metadata;
  if (succeeded(p.parseOptionalComma()) && p.parseAttribute(metadata))
    return {};
  if (p.parseGreater())
    return {};
  return FnMetadataAttr::get(p.getContext(), argConventions, *effects,
                             metadata);
}

void FnMetadataAttr::print(AsmPrinter &p) const {
  p << "<[";
  llvm::interleaveComma(getArgConventions(), p, [&](ArgConvention convention) {
    p << stringifyArgConvention(convention);
  });
  p << "], \"" << impl::stringifyFnEffects(getFnEffects().getImpl()) << '"';
  if (FnMetadataAttrInterface metadata = getMetadata())
    p << ", " << metadata;
  p << '>';
}

Type FnMetadataAttr::getType() const {
  // TODO: `non_struct_type` is not accurate, but we only need a type in order
  // to use the attribute in a parameter expression. A dedicated type would make
  // more sense here.
  return NonStructTypeType::get(getContext());
}

/// The metadata of a function type is never a parameter expression that needs
/// further evaluation: it only aggregates already-evaluated data.
bool FnMetadataAttr::isConstant() const { return true; }

FnMetadataAttr FnMetadataAttr::getWithFnEffects(FnEffects effects) const {
  return get(getContext(), getArgConventions(), effects, getMetadata());
}

FnMetadataAttr
FnMetadataAttr::getWithMetadata(FnMetadataAttrInterface metadata) const {
  return get(getContext(), getArgConventions(), getFnEffects(), metadata);
}

//===----------------------------------------------------------------------===//
// TargetParamAttr
//===----------------------------------------------------------------------===//

Attribute TargetParamAttr::parse(AsmParser &p, Type type) {
  auto targetType = ::dyn_cast_or_null<TargetType>(type);
  if (!targetType) {
    p.emitError(p.getCurrentLocation(),
                "target parameter expected a target type");
    return {};
  }

  // Otherwise, parse the whole target info attribute.
  TargetInfoAttr target;
  if (p.parseCustomAttributeWithFallback(target))
    return {};
  return TargetParamAttr::get(target);
}

void TargetParamAttr::print(AsmPrinter &p) const { getTarget().print(p); }

Type TargetParamAttr::getType() const { return TargetType::get(getContext()); }

//===----------------------------------------------------------------------===//
// GetTargetPluginAttr
//===----------------------------------------------------------------------===//

LogicalResult
GetTargetPluginAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                            TypedAttr target, TypedAttr fallback, Type type) {
  if (!isa<TargetType>(target.getType()))
    return emitError() << "target must have !kgen.target type";
  if (fallback.getType() != type)
    return emitError() << "fallback type " << fallback.getType()
                       << " does not match result type " << type;
  return success();
}

TypedAttr GetTargetPluginAttr::get(TypedAttr target, TypedAttr fallback,
                                   Type type) {
  assert(fallback.getType() == type &&
         "target plugin fallback must have the result type");
  if (auto targetAttr = dyn_cast<TargetParamAttr>(target)) {
    TypedAttr plugin = targetAttr.getTarget().getOpaquePlugin();
    if (!plugin)
      return fallback;
    if (plugin.getType() == type)
      return plugin;
  }

  return Base::get(target.getContext(), target, fallback, type);
}

/// Describe why a literal target's payload can never satisfy the requested
/// type, or return nullopt if it might. Types that still mention parameters are
/// left alone: substitution may yet make them agree, which is what keeps the
/// expression unresolved.
static std::optional<std::string> describePluginTypeMismatch(TypedAttr target,
                                                             Type type) {
  auto targetAttr = dyn_cast<TargetParamAttr>(target);
  if (!targetAttr)
    return std::nullopt;
  TypedAttr plugin = targetAttr.getTarget().getOpaquePlugin();
  if (!plugin)
    return std::nullopt;

  Type pluginType = plugin.getType();
  if (pluginType == type || isParameterizedType(pluginType) ||
      isParameterizedType(type))
    return std::nullopt;
  return "target 'opaque_plugin' has type '" + mlir::debugString(pluginType) +
         "'; expected a value of type '" + mlir::debugString(type) + "'";
}

TypedAttr
GetTargetPluginAttr::getChecked(function_ref<InFlightDiagnostic()> emitError,
                                TypedAttr target, TypedAttr fallback,
                                Type type) {
  if (failed(verify(emitError, target, fallback, type)))
    return {};
  if (std::optional<std::string> mismatch =
          describePluginTypeMismatch(target, type)) {
    emitError() << *mismatch;
    return {};
  }
  return get(target, fallback, type);
}

/// A target parameter only becomes a literal after substitution, which cannot
/// report through `getChecked`, so the mismatch is diagnosed here instead.
FailureOr<TypedAttr> GetTargetPluginAttr::evaluateWithContext(
    ParameterEvaluationContext &context) const {
  if (std::optional<std::string> mismatch =
          describePluginTypeMismatch(getTarget(), getType()))
    context.emitMaterializationError(*mismatch);
  return failure();
}

TypedAttr GetTargetPluginAttr::get(MLIRContext *ctx, TypedAttr target,
                                   TypedAttr fallback, Type type) {
  return get(target, fallback, type);
}

TypedAttr
GetTargetPluginAttr::getChecked(function_ref<InFlightDiagnostic()> emitError,
                                MLIRContext *ctx, TypedAttr target,
                                TypedAttr fallback, Type type) {
  return getChecked(emitError, target, fallback, type);
}

bool GetTargetPluginAttr::isConstant() const { return false; }

/// A target is a constant unless its opaque plugin payload carries an
/// unevaluated parameter expression.
bool TargetParamAttr::isConstant() const {
  Attribute plugin = getTarget().getOpaquePlugin();
  return !plugin || ParameterAttr::isSimpleConstant(plugin);
}

//===----------------------------------------------------------------------===//
// StructAttr
//===----------------------------------------------------------------------===//

static ParseResult parseStructElements(AsmParser &p,
                                       SmallVector<TypedAttr> &values,
                                       StructType type) {
  std::optional<SmallVector<Type>> elementTypes = type.getElementTypes();
  if (!elementTypes)
    return p.emitError(p.getCurrentLocation(),
                       "cannot parse elements of parametric struct");
  return failableInterleave(
      *elementTypes,
      [&](Type type) {
        return parseParamValue(p, values.emplace_back(), type);
      },
      [&] { return p.parseComma(); });
}

static void printStructElements(AsmPrinter &p, ArrayRef<TypedAttr> values,
                                StructType type) {
  llvm::interleaveComma(values, p,
                        [&](TypedAttr value) { printParamValue(p, value); });
}

OptionalParseResult StructType::parseValue(AsmParser &p,
                                           TypedAttr &value) const {
  if (failed(p.parseOptionalLBrace()))
    return std::nullopt;
  SmallVector<TypedAttr> values;
  if (failed(parseStructElements(p, values, *this)))
    return failure();
  value = StructAttr::get(values, *this);
  return p.parseRBrace();
}

LogicalResult StructType::printValue(AsmPrinter &p, TypedAttr value,
                                     KGENParamPrinter &printer) const {
  auto structAttr = ::dyn_cast<StructAttr>(value);
  if (!structAttr)
    return failure();
  p << "{ ";
  llvm::interleaveComma(structAttr.getValues(), p, [&](TypedAttr value) {
    printer.printParamValue(p, value);
  });
  p << " }";
  return mlir::success();
}

/// The struct attribute is a constant if all element values are constants.
bool StructAttr::isConstant() const {
  return llvm::all_of(getValues(), ParameterAttr::isSimpleConstant);
}

LogicalResult StructAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                                 ArrayRef<TypedAttr> values, StructType type) {
  std::optional<SmallVector<Type>> types = type.getElementTypes();
  if (!types)
    return emitError() << "cannot verify struct attribute with parametric type";
  if (types->size() != values.size())
    return emitError() << "struct attribute type requires " << types->size()
                       << " elements but value has " << values.size();
  for (auto [idx, value, type] :
       llvm::zip(llvm::seq<unsigned>(0, types->size()), values, *types)) {
    if (value.getType() != type) {
      return emitError() << "struct element #" << idx << " has type "
                         << value.getType() << " but expected " << type;
    }
  }
  return success();
}

StructType structTypeFromValues(ArrayRef<TypedAttr> values) {
  SmallVector<Type> types;
  types.reserve(values.size());
  for (TypedAttr value : values)
    types.push_back(value.getType());
  return StructType::get(types);
}

StructAttr StructAttr::get(ArrayRef<TypedAttr> values) {
  assert(!values.empty() && "expected at least one value");
  return StructAttr::get(values, structTypeFromValues(values));
}

StructAttr StructAttr::getChecked(function_ref<InFlightDiagnostic()> emitError,
                                  ArrayRef<TypedAttr> values) {
  StructType type = structTypeFromValues(values);
  if (failed(verify(emitError, values, type)))
    return {};
  return StructAttr::get(values, type);
}

//===----------------------------------------------------------------------===//
// StructExtractAttr
//===----------------------------------------------------------------------===//

TypedAttr StructExtractAttr::get(TypedAttr structValue, unsigned fieldNo) {
  auto structType = ::cast<StructType>(structValue.getType());
  std::optional<SmallVector<Type>> elementTypes = structType.getElementTypes();
  assert(elementTypes && "cannot extract from parametric struct");
  assert(fieldNo < elementTypes->size() && "struct extract index out of range");
  auto fieldNoAttr =
      IntegerAttr::get(IndexType::get(structType.getContext()), fieldNo);
  return get(structValue, fieldNoAttr, (*elementTypes)[fieldNo]);
}

TypedAttr StructExtractAttr::get(TypedAttr structValue, TypedAttr fieldIdx,
                                 Type resultType) {
  if (auto value = dyn_cast<StructAttr>(structValue))
    if (auto fieldIdxAttr = dyn_cast<IntegerAttr>(fieldIdx))
      return value.getValues()[fieldIdxAttr.getInt()];
  if (::isa<UninitMemAttr>(structValue))
    return UninitMemAttr::get(resultType);

  return Base::get(structValue.getContext(), structValue, fieldIdx, resultType);
}

StructExtractAttr StructExtractAttr::getFromBytecode(TypedAttr structValue,
                                                     TypedAttr fieldIdx,
                                                     Type resultType) {
  return Base::get(resultType.getContext(), structValue, fieldIdx, resultType);
}

//===----------------------------------------------------------------------===//
// UntaggedUnionAttr
//===----------------------------------------------------------------------===//

bool UntaggedUnionAttr::isConstant() const {
  return !isParameterizedType(getType()) &&
         llvm::all_of(getFragments(), [](TypedAttr fragment) {
           return ParameterAttr::isSimpleConstant(fragment);
         });
}

LogicalResult
UntaggedUnionAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                          ArrayRef<TypedAttr> fragments,
                          UntaggedUnionType type) {
  for (TypedAttr fragment : fragments) {
    if (isa<IntegerAttr>(fragment) && fragment.getType().isInteger(8))
      continue;
    if (isa<PointerType, FuncType>(fragment.getType()))
      continue;
    if (auto generator = dyn_cast<GeneratorType>(fragment.getType());
        generator && isa<FuncType>(generator.getBody()))
      continue;
    return emitError()
           << "union fragments must be bytes, pointers or function symbols";
  }
  return success();
}

//===----------------------------------------------------------------------===//
// VariantAttr
//===----------------------------------------------------------------------===//

LogicalResult VariantAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                                  TypedAttr value, unsigned index,
                                  VariantType type) {
  if (index >= type.getNumTypes())
    return emitError() << "variant index " << index << " is out of bounds";
  if (type.getType(index) == value.getType())
    return success();
  return emitError() << "variant attribute value type " << value.getType()
                     << " does not match type at index " << index
                     << " which is " << type.getType(index);
}

/// The variant attribute is a constant if the value type is a constant and its
/// type is not parameterized. It is possible to materialize a constant value
/// for a parametric variant type.
bool VariantAttr::isConstant() const {
  return ParameterAttr::isSimpleConstant(getValue()) &&
         !isParameterizedType(getType());
}

//===----------------------------------------------------------------------===//
// EnvAttr
//===----------------------------------------------------------------------===//

LogicalResult EnvAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                              DictionaryAttr values) {
  // Only index, bool, string, and unit attributes are allowed.
  for (const NamedAttribute &attr : values) {
    Attribute value = attr.getValue();
    if (auto intVal = ::dyn_cast<IntegerAttr>(value)) {
      if (!::isa<IndexType>(intVal.getType()))
        return emitError() << "environment value " << attr.getName()
                           << " is an integer not of `index` type";
    } else if (auto strVal = ::dyn_cast<StringAttr>(value)) {
      if (!::isa<StringType>(strVal.getType()))
        return emitError() << "environment value " << attr.getName()
                           << " is a string not of `!kgen.string` type";
    } else if (!::isa<UnitAttr>(value)) {
      return emitError() << "environment value " << attr.getName()
                         << " is neither an index, string, or unit attribute";
    }
  }
  return success();
}

ErrorOr<EnvAttr> EnvAttr::parseDefines(MLIRContext *ctx,
                                       ArrayRef<std::string> defines) {
  NamedAttrList attrs;
  Builder b(ctx);
  for (StringRef define : defines) {
    size_t idx = define.find("=");
    // If '=' is not present in the string, then this is a unit define.
    if (idx == StringRef::npos) {
      if (attrs.set(define, b.getUnitAttr()))
        return Error("'" + define + "' was defined more than once");
      continue;
    }
    StringRef name = define.slice(0, idx);
    StringRef value = define.slice(idx + 1, StringRef::npos);

    // Try to convert the value to an integer.
    APInt intVal(IndexType::kInternalStorageBitWidth, 0);
    if (!value.getAsInteger(/*Radix=*/10, intVal)) {
      if (attrs.set(name, b.getIndexAttr(intVal.getSExtValue())))
        return Error("'" + define + "' was defined more than once");
      continue;
    }

    // Otherwise, use it as a string value.
    if (attrs.set(name, StringAttr::get(value, StringType::get(ctx))))
      return Error("'" + define + "' was defined more than once");
  }

  return EnvAttr::get(attrs.getDictionary(ctx));
}

EnvAttr EnvAttr::extend(EnvAttr attr) {
  NamedAttrList values = getValues();
  for (NamedAttribute val : attr.getValues()) {
    // If the key exists, then we remove it so that we overwrite.
    if (values.getNamed(val.getName()))
      values.erase(val.getName());

    values.append(val);
  }

  return EnvAttr::get(values.getDictionary(attr.getContext()));
}

static TypedAttr implicitConversionToString(Attribute stored, Type desired) {
  if (!stored)
    return {};
  if (auto integerValue = dyn_cast<mlir::IntegerAttr>(stored)) {
    if (auto desiredStringType = dyn_cast<StringType>(desired)) {
      SmallString<32> strValue;
      integerValue.getValue().toString(strValue, /*Radix=*/10, /*Signed=*/true);
      return StringAttr::get(strValue, desiredStringType);
    }
  }
  return {};
}

ErrorOr<TypedAttr> EnvAttr::queryValue(StringRef name, Type outputType) const {
  MLIRContext *ctx = getContext();
  Attribute value = getValues().get(name);

  // Mental model of EnvAttr is a bit complicated.
  //
  // There are three possible types of stored values:
  // int (index)
  // string
  // unit

  // There are two types involved: (1) the type of the stored value,
  // and (2) the type being requested by the ParamOperatorAttr.
  // They do not necessarily match! It is permitted to query an integer
  // attribute and request a string output, the code below handles that.
  //
  // If the requested type is string or index, the attribute MUST
  // exist in the dictionary. If the requested type is bool and the attribute
  // does not exist, then the code returns false.

  if (isa<IndexType, StringType>(outputType) && !value) {
    return Error("define '" + name +
                 "' does not exist, please provide it via -D");
  }

  if (isa<IndexType>(outputType)) {
    if (auto intVal = dyn_cast<IntegerAttr>(value))
      return intVal;
    return Error("define '" + name + "' is not an integer, got " +
                 mlir::debugString(value));
  }

  if (isa<StringType>(outputType)) {
    if (auto strVal = dyn_cast<StringAttr>(value))
      return strVal;
    // This supports converting from IntegerAttr to StringAttr.
    if (TypedAttr stringAttr = implicitConversionToString(value, outputType))
      return stringAttr;
    return Error("define '" + name + "' is not a string, got " +
                 mlir::debugString(value));
  }

  // Now, the only remaining legal type on the ParamOperatorAttr is i1.
  assert(cast<IntegerType>(outputType).isSignlessInteger(1));
  // The only legal attr is a UnitAttr, its absence/presence means True/False.
  // Here we do not even cast the value to UnitAttr, just check its presence.
  return BoolAttr::get(ctx, static_cast<bool>(value));
}

//===----------------------------------------------------------------------===//
// ParamOperatorAttr
//===----------------------------------------------------------------------===//

ParamOperatorAttr
ParamOperatorAttr::getFromBytecode(POC opcode, ArrayRef<TypedAttr> operands,
                                   Type type) {
  return Base::get(type.getContext(), opcode, operands, type);
}

/// The 'apply' operator is able to call a generator value inside a parameter
/// expression. Therefore, it is one place where an index parameter reference
/// can cross upwards across a signature. We need to decrement any index
/// references in the result type of the signature because we are pulling it out
/// of the signature. See STCHDDDOS for more. This is STCHDDDOS-B.
static Type upbindApplyResult(Type resultType) {
  IndexDepthAdjuster adjuster(/*adjustDepth=*/-1);
  return adjuster.replace(resultType);
}

/// Verify the apply and apply_result ParameterOperatorExprs.
static LogicalResult
verifyApplyLike(ArrayRef<TypedAttr> operands, bool isApplyResult,
                function_ref<InFlightDiagnostic()> emitError) {
  StringRef prefix = isApplyResult ? "'apply_result_slot' " : "'apply' ";
  if (operands.empty())
    return emitError() << prefix << "expected a callee operand";

  auto callee = operands.front();

  auto sigGen = cast<FuncTypeGeneratorType>(operands.front().getType());
  if (!sigGen.getInputParamTypes().empty())
    return emitError() << prefix << "function cannot be parametric: " << callee;

  FuncType sig = sigGen.getBody();
  // Verify the inputs.
  // Drop the callee and the result slot type for apply_result.
  operands = operands.drop_front();
  ArrayRef<Type> inputTypes = sig.getArguments();
  if (isApplyResult)
    inputTypes = inputTypes.drop_back();

  if (operands.size() != inputTypes.size()) {
    return emitError() << "'apply' function expected " << inputTypes.size()
                       << " inputs but got " << operands.size() << "\n";
  }
  for (auto [i, operand, type] : llvm::enumerate(operands, inputTypes)) {
    Type expected = upbindApplyResult(type);
    // This is a strict type equality check, sugar shouldn't be allowed in the
    // way, otherwise we can't print/parse the operation.
    if (operand.getType() != expected) {
      auto diag = emitError()
                  << "'apply' operand #" << i << " type " << operand.getType()
                  << " does not match expected type " << expected;
      diag.attachNote() << "callee: " << callee;
      return failure();
    }
  }

  return success();
}

static LogicalResult verifyApply(ArrayRef<TypedAttr> operands, Type type,
                                 function_ref<InFlightDiagnostic()> emitError) {
  if (failed(verifyApplyLike(operands, /*isApplyResult=*/false, emitError)))
    return failure();

  // Verify the result.
  auto sig = cast<FuncTypeGeneratorType>(operands.front().getType()).getBody();
  if (sig.getResults().size() != 1)
    return emitError() << "'apply' function must return one result";
  Type resultType = upbindApplyResult(sig.getResults().front());
  if (type != resultType)
    return emitError() << "'apply' function result type must be " << type
                       << " but got " << resultType;

  return success();
}

static LogicalResult
verifyApplyResultSlot(ArrayRef<TypedAttr> operands, Type type,
                      function_ref<InFlightDiagnostic()> emitError) {
  if (failed(verifyApplyLike(operands, /*isApplyResult=*/true, emitError)))
    return failure();

  auto sig = cast<FuncTypeGeneratorType>(operands.front().getType()).getBody();
  // TODO: Cannot check !lit.ref reference types in KGEN.
  auto resultArgType = upbindApplyResult(sig.getArguments().back());
  if (auto resultPtr = dyn_cast<PointerType>(resultArgType)) {
    auto expectedResult = resultPtr.getElementType();
    if (expectedResult != type)
      return emitError() << "'apply_result' function result type must be "
                         << expectedResult << " but got " << type;
  }
  return success();
}

static LogicalResult
verifyVariadicPtrMap(ArrayRef<TypedAttr> operands, Type type,
                     function_ref<InFlightDiagnostic()> emitError) {
  if (operands.size() != 2)
    return emitError() << "'variadic_ptr_map' requires 2 operands";

  auto srcVariadic = dyn_cast<ParamListType>(operands[0].getType());
  if (!srcVariadic || !isa<TypeType, ParamType>(srcVariadic.getElementType()) ||
      type != srcVariadic)
    return emitError() << "'variadic_ptr_map' operand should have "
                          "!kgen.param_list<!kgen.type> type, not "
                       << operands[0].getType();
  if (!operands[1].getType().isIndex())
    return emitError()
           << "'variadic_ptr_map' addr space operand should have 'index' type";

  return success();
}

static LogicalResult
verifyVariadicPtrRemoveMap(ArrayRef<TypedAttr> operands, Type type,
                           function_ref<InFlightDiagnostic()> emitError) {
  if (operands.size() != 1)
    return emitError() << "'variadic_ptrremove_map' requires 1 operand";

  auto srcVariadic = dyn_cast<ParamListType>(operands[0].getType());
  if (!srcVariadic || // May still be parametric
      !isa<TypeType>(srcVariadic.getElementType()))
    return emitError() << "'variadic_ptrremove_map' operand should have "
                          "!kgen.param_list<!kgen.type> type, not "
                       << operands[0].getType();
  auto dstVariadic = dyn_cast<ParamListType>(type);
  if (!dstVariadic || !isa<TypeType>(dstVariadic.getElementType()))
    return emitError() << "'variadic_ptrremove_map' result should be "
                          "!kgen.param_list<!kgen.type> type, not "
                       << type;
  return success();
}

LogicalResult ParamOperatorAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError, POC opcode,
    ArrayRef<TypedAttr> operands, Type type) {
  // All the operand types must match except for these operators.
  switch (opcode) {
  case POC::Cond:
  case POC::TargetHasFeature:
  case POC::TargetGetField:
  case POC::GetEnv:
  case POC::GetSizeOf:
  case POC::GetAlignOf:
  case POC::Apply:
  case POC::ApplyResultSlot:
  case POC::Rebind:
  case POC::PtrBitcast:
  case POC::AttrToStr:
  case POC::DataToStr:
  case POC::VariadicPtrMap:
  case POC::VariadicPtrRemoveMap:
    break;
  default:
    if (!llvm::all_of(operands, [&](auto operand) {
          return operand.getType() == operands.front().getType();
        }))
      return emitError() << "operand type mismatch";
  }

  // Check invariants on the expression.
  switch (opcode) {
  case POC::Add:
  case POC::Mul:
  case POC::MulNoWrap:
  case POC::And:
  case POC::Or:
  case POC::Xor:
  case POC::Max:
  case POC::Min:
    if (operands.empty())
      return emitError() << stringifyEnum(opcode)
                         << " operator must have at least one operand";
    if (type != operands[0].getType())
      return emitError() << "result type should match operand types";
    // Check the types that are supported.
    if (type.isIntOrIndex())
      break; // Index and fixed-width integer types supported for all of these.
    if (sugarIsa<SIMDType>(type))
      break;
    return emitError() << "operator requires an index, integer or float type";
    break;
  // Binary expressions.
  case POC::Shl:
  case POC::Shr:
  case POC::Div:
  case POC::Mod:
  case POC::DivS:
  case POC::DivU:
  case POC::CeilDivS:
  case POC::CeilDivU:
  case POC::FloorDivS:
  case POC::RemS:
  case POC::RemU:
    if (operands.size() != 2)
      return emitError() << stringifyEnum(opcode) << " must have two operands";
    if (type != operands[0].getType())
      return emitError() << "result type should match operand types";
    if (!operands[0].getType().isIntOrIndex() &&
        !sugarIsa<SIMDType>(operands[0].getType()))
      return emitError() << "operator requires an index or integer type";
    break;
  case POC::EQ:
  case POC::LT:
  case POC::LE:
    if (operands.size() != 2)
      return emitError() << "comparison operators must have two operands";
    if (!KGEN::isSIMDOf<KGENDType::kBool>(type))
      return emitError() << "comparisons return simd<bool>";
    // Comparisons are numeric. Equality over a non-numeric value domain is
    // `#kgen.param.identical`, which answers one scalar bool rather than a
    // lane-wise result.
    if (!sugarIsa<SIMDType, IntegerType, IndexType, FloatType>(
            operands.front().getType()))
      return emitError() << stringifyEnum(opcode)
                         << " operands must be numeric; use "
                            "'#kgen.param.identical' to compare values of type "
                         << operands.front().getType();
    // Allows almost every thing (index/float/bool/simd) for the operands.
    break;
  case POC::CurrentTarget:
    if (!operands.empty())
      return emitError() << "'current_target' expected no operands";
    if (!llvm::isa<TargetType>(type))
      return emitError() << "'current_target' must return a target type";
    break;
  case POC::TargetHasFeature:
  case POC::TargetGetField:
    if (operands.size() != 2)
      return emitError() << "target_get_field must have two operands";
    if (!llvm::isa<TargetType>(operands[0].getType()))
      return emitError() << "target_get_field operand 0 must be a target type";
    if (!llvm::isa<StringType>(operands[1].getType()))
      return emitError() << "target_get_field operand 1 must be a string type";
    break;
  case POC::CrossCompilation:
    if (!operands.empty())
      return emitError() << "'cross_compilation' expected no operands";
    if (!type.isInteger(1))
      return emitError() << "cross_compilation return i1";
    break;
  case POC::AcceleratorArch:
    if (!operands.empty())
      return emitError() << "'accelerator_arch' expected no operands";
    if (!llvm::isa<StringType>(type))
      return emitError() << "'accelerator_arch' must return a string type";
    break;
  case POC::GetSizeOf:
  case POC::GetAlignOf:
    if (operands.size() != 2) {
      return emitError() << stringifyEnum(opcode)
                         << " operator requires two operands";
    }
    if (!isTypeExpr(operands.front())) {
      return emitError() << stringifyEnum(opcode)
                         << " operand 0 should be a type expression";
    }
    if (!::isa<TargetType>(operands[1].getType())) {
      return emitError() << stringifyEnum(opcode)
                         << " operand 1 should be a !kgen.target";
    }
    if (type != SIMDType::getScalarIndexType(type.getContext()))
      return emitError() << stringifyEnum(opcode)
                         << " should return !kgen.scalar<index>";
    break;
  case POC::Apply:
    if (failed(verifyApply(operands, type, emitError)))
      return failure();
    break;
  case POC::ApplyResultSlot:
    if (failed(verifyApplyResultSlot(operands, type, emitError)))
      return failure();
    break;
  case POC::Rebind:
    if (operands.size() != 1)
      return emitError() << "'rebind' expects one operand";
    break;
  case POC::Cond:
    if (operands.size() != 3)
      return emitError() << "conditional expressions must have three operands";
    if (!isScalarOf<KGENDType::kBool>(operands[0].getType()))
      return emitError() << "conditional expression operand 0 must be a "
                         << "`scalar<bool>`";
    if (!isEqualCanon(operands[1].getType(), operands[2].getType()))
      return emitError() << "conditional expression operands 1 and 2 must have "
                            "the same type";
    if (!isEqualCanon(operands[1].getType(), type))
      return emitError() << "result type should match operands 1 and 2 types";
    break;
  case POC::GetEnv:
    if (operands.size() != 1 || !::isa<StringType>(operands.front().getType()))
      return emitError() << "'get_env' expects one string-typed operand";
    if (auto intType = ::dyn_cast<IntegerType>(type)) {
      if (!intType.isSignlessInteger(1))
        return emitError() << "'get_env' must return index, i1, or string";
    } else if (!::isa<IndexType, StringType>(type)) {
      return emitError() << "'get_env' must return index, i1, or string";
    }
    break;
  case POC::PtrBitcast:
    if (operands.size() != 1)
      return emitError() << "'ptr_bitcast' expects one operand";
    if (!::isa<PointerType>(type) ||
        !::isa<PointerType>(operands.front().getType()))
      return emitError() << "'ptr_bitcast' requires operand and result types "
                            "to both be pointers";
    break;
  case POC::LoadFromMem:
    if (operands.size() != 1)
      return emitError() << "'load_from_mem' expects one operand";
    break;
  case POC::VariadicPtrMap:
    return verifyVariadicPtrMap(operands, type, emitError);
  case POC::VariadicPtrRemoveMap:
    return verifyVariadicPtrRemoveMap(operands, type, emitError);
  case POC::AttrToStr:
    break;
  case POC::DataToStr:
    if (operands.size() != 2)
      return emitError() << "'data_to_str' expects two operands, one "
                            "string slice and a variadic of string slices";

    if (!isEqualCanon(ParamListType::get(operands[0].getType()),
                      operands[1].getType()))
      return emitError() << "'data_to_str' expects two operands, one "
                            "string slice and a variadic of string slices\n"
                         << operands[0].getType() << "\n"
                         << operands[1].getType();

    break;
  case POC::StringAddress:
    if (operands.size() != 1 || !::isa<StringType>(operands[0].getType()))
      return emitError() << "'string_address' expects one '!kgen.string'";
    break;
  case POC::StrConcat:
    // Already checked the input/result types all match.
    if (operands.size() != 2 || !::isa<StringType>(operands[0].getType()))
      return emitError() << "'str_concat' expects two !kgen.string operands";
    break;
  case POC::FunctionGetArgTypes:
    if (operands.size() != 1)
      return emitError() << "'function_get_arg_types' expects one "
                            "!kgen.func operand, but got nothing.";
    auto operand = operands[0];
    if (auto paramRef1 = sugarDynCast<ParamDeclRefAttr>(operand)) {
      if (auto paramRefType1 = sugarDynCast<ParamType>(paramRef1.getType())) {
        auto param1 = paramRefType1.getParam();
        if (!::isa<ParamDeclRefAttr>(param1))
          return emitError() << "'function_get_arg_types' operand paramref's "
                                "type should be a typeconstantattr, but got: "
                             << param1;
      } else {
        return emitError() << "'function_get_arg_types' operand paramref's "
                              "type should be a signature, but got: "
                           << paramRef1.getType();
      }
    } else if (auto typeConstAttr = sugarDynCast<TypeParamAttr>(operand)) {
      auto mlirType = typeConstAttr.getMlirType();
      if (!::isa<FuncTypeGeneratorType>(mlirType))
        return emitError()
               << "'function_get_arg_types' operand typeconstantattr's mlir "
                  "type should be a signature, but got: "
               << mlirType;
    } else if (auto paramIndexRef = sugarDynCast<ParamIndexRefAttr>(operand)) {
      auto mlirType = paramIndexRef.getType();
      if (::isa<ParamType>(mlirType)) {
        // Do nothing, is fine
      } else if (::isa<FuncTypeGeneratorType>(mlirType)) {
        // Do nothing, is fine
      } else
        return emitError()
               << "'function_get_arg_types' operand paramindexref's type "
                  "should be a paramref or signature, but got: "
               << mlirType;
    } else if (FuncSymbolGenerator::dynCast(operand)) {
      // Do nothing, is fine.
    } else {
      return emitError()
             << "'function_get_arg_types' expects one kgen.paramref or "
                "typeconstantattr operand, but got: "
             << operand;
    }
    break;
  }
  return success();
}

/// If the specified attribute is a ParamOperatorAttr with the specified opcode,
/// return it.  Otherwise return null.
static ParamOperatorAttr dyn_castPE(POC opcode, TypedAttr value) {
  if (auto expr = sugarDynCast<ParamOperatorAttr>(value))
    if (expr.getOpcode() == opcode)
      return expr;
  return {};
}

/// Duplicate the operands in-place for ops like `min` and `max`.
static void deduplicateOperands(SmallVectorImpl<TypedAttr> &operands) {
  llvm::SetVector<TypedAttr, SmallVector<TypedAttr>, SmallPtrSet<Attribute, 4>>
      uniqueOperands(operands.begin(), operands.end());
  operands = uniqueOperands.takeVector();
}

template <typename... OpFns>
static bool isSpecialConstant(SIMDAttr cst, OpFns &&...ops) {
  KGENDType dtype = *cst.getType().getResolvedDType();

  if (dtype.isBool()) {
    auto fn = KGEN::Detail::getOpFnOfType<bool>(std::forward<OpFns>(ops)...);
    if constexpr (!std::is_same_v<decltype(fn), std::nullopt_t>)
      return llvm::all_of(cst.getValues(), [fn](DTypeValue val) {
        return fn(val.getBoolVal());
      });
  }
  if (dtype.isFloat()) {
    auto fn = KGEN::Detail::getOpFnOfType<APFloat>(std::forward<OpFns>(ops)...);
    if constexpr (!std::is_same_v<decltype(fn), std::nullopt_t>)
      return llvm::all_of(cst.getValues(), [fn](DTypeValue val) {
        return fn(val.getFloatVal());
      });
  }
  if (dtype.isIntLike()) {
    // TODO: not sure whether we need to handle index specially here...
    auto fn = KGEN::Detail::getOpFnOfType<APSInt>(std::forward<OpFns>(ops)...);
    if constexpr (!std::is_same_v<decltype(fn), std::nullopt_t>)
      return llvm::all_of(cst.getValues(),
                          [fn](DTypeValue val) { return fn(val.getIntVal()); });
  }

  llvm_unreachable("unhandled dtype");
}

/// Given a fully associative variadic integer operation, constant fold any
/// constant operands and move them to the right.  If the whole expression is
/// constant, then return that, otherwise update the operands list.
template <typename... OpFns>
static Attribute
simplifyAssocOp(POC opcode, SmallVectorImpl<TypedAttr> &operands,
                bool shouldDeduplicateOperands, OpFns &&...ops) {
  if (operands.size() == 1)
    return operands[0];

  // Flatten any of the same operation into the operand list:
  // `(add x, (add y, z))` => `(add x, y, z)`.
  for (size_t i = 0, e = operands.size(); i != e; ++i) {
    if (auto subexpr = dyn_castPE(opcode, operands[i])) {
      operands[i] = operands[e - 1];
      operands[e - 1] = nullptr;
      --e;
      --i;
      operands.append(subexpr.getOperands().begin(),
                      subexpr.getOperands().end());
    }
  }

  auto it = llvm::remove_if(operands, [](TypedAttr attr) { return !attr; });
  operands.erase(it, operands.end());

  // If allowed, deduplicate operands after flattening
  if (shouldDeduplicateOperands)
    deduplicateOperands(operands);

  // Impose an ordering on the operands, pushing subexpressions to the left and
  // constants to the right, with ParamRefs in the middle - but predictably
  // ordered w.r.t. each other.
  llvm::stable_sort(operands, ParameterAttr::compare);

  // Merge any constants, they will appear at the back of the operand list now.
  if (llvm::isa<SIMDAttr>(operands.back())) {
    while (operands.size() >= 2 &&
           llvm::isa<SIMDAttr>(operands[operands.size() - 2])) {
      Attribute c1 = operands[operands.size() - 2];
      Attribute c2 = operands.back();
      if (auto resultConstant =
              foldSIMDOp({c1, c2}, std::get<0>(std::forward<OpFns>(ops))...)) {
        operands.pop_back();
        operands.pop_back();
        operands.push_back(resultConstant);
      } else {
        // If we couldn't fold the two values, bail.
        break;
      }
    }
    auto resultCst = llvm::cast<SIMDAttr>(operands.back());
    // Destructive constant
    if (isSpecialConstant(resultCst, std::get<2>(std::forward<OpFns>(ops))...))
      return resultCst;

    // Identity constant.
    if (operands.size() != 1 &&
        isSpecialConstant(resultCst,
                          std::get<1>(std::forward<OpFns>(ops))...)) {
      operands.pop_back();
    }
  }

  return operands.size() == 1 ? operands[0] : Attribute();
}

struct DecomposedAddend {
  POC opcode;
  TypedAttr nonConstant;
  ArrayRef<DTypeValue> constant;

  // cache the original operand to avoid reconstruction.
  TypedAttr expression;
};

/// Analyze an operand to an add.  If it is a multiplication by a constant (e.g.
/// `(a*b*42)` then split it into the non-constant and the constant portions
/// (e.g. `a*b` and `42`).  Otherwise return the operand as the first value and
/// null as the second (stand-in for "multiplication by 1").
static DecomposedAddend decomposeAddend(TypedAttr operand) {
  auto mul = sugarDynCast<ParamOperatorAttr>(operand);
  if (mul && llvm::is_contained({POC::MulNoWrap, POC::Mul}, mul.getOpcode())) {
    if (auto cst = sugarDynCast<SIMDAttr>(mul.getOperands().back())) {
      auto nonCst = ParamOperatorAttr::get(mul.getOpcode(),
                                           mul.getOperands().drop_back());
      return {mul.getOpcode(), nonCst, cst.getValues(), operand};
    }
  }

  auto opcode = mul ? mul.getOpcode() : POC::Mul;
  return {opcode, operand, {}, operand};
}

static Attribute simplifyAdd(SmallVectorImpl<TypedAttr> &operands) {
  if (auto result = simplifyAssocOp(
          POC::Add, operands, false,
          std::make_tuple(
              /*folder*/ [](APSInt lhs, APSInt rhs) { return lhs + rhs; },
              /*idCst*/ [](APSInt cst) { return cst.isZero(); },
              /*dstCst*/ [](APSInt) { return false; }),
          std::make_tuple(
              /*folder*/ [](APFloat lhs, APFloat rhs) { return lhs + rhs; },
              /*idCst*/ [](APFloat cst) { return cst.isZero(); },
              /*dstCst*/ [](APFloat) { return false; }),
          std::make_tuple(
              /*folder*/ [](bool lhs, bool rhs) { return (bool)(lhs ^ rhs); },
              /*idCst*/ [](bool cst) { return !cst; },
              /*dstCst*/ [](bool) { return false; })))
    return result;

  // NOTE: `simplifyAdd` is an EXTREMELY hot path, pay more attention to
  // performance.
  const SIMDType simdType = cast<SIMDType>(operands[0].getType());
  const KGENDType dtype = *simdType.getResolvedDType();
  const int64_t simdSize = *simdType.getResolvedSize();
  if (!dtype.isSInt() && !dtype.isUInt())
    return {};

  bool needToMerge = false;
  // A map from non-constant part to the decomposed addends.
  llvm::SmallDenseMap<TypedAttr, SmallVector<DecomposedAddend>> addendMap;
  for (auto &op : operands) {
    DecomposedAddend addend = decomposeAddend(op);
    SmallVector<DecomposedAddend> &toPush = addendMap[addend.nonConstant];
    toPush.push_back(addend);
    if (toPush.size() > 1)
      needToMerge = true;
  }

  // early return if we don't need to merge any addends
  if (!needToMerge)
    return {};

  SmallVector<TypedAttr> newOperands;
  for (auto [nonConstant, addends] : addendMap) {
    // If there is just one addend, the original expression is the operand
    if (addends.size() == 1) {
      newOperands.push_back(addends[0].expression);
      continue;
    }

    assert(addends.size() > 1);
    size_t numOnes = 0;
    // Fold directly on the constant value to avoid creating intermediate
    // attribute for performance.
    SmallVector<DTypeValue> folded;
    POC opCode = KGEN::POC::Mul;
    for (auto addend : addends) {
      if (addend.constant.empty()) {
        numOnes++;
        continue;
      }

      // Infer the preferred multiplication opcode from two decomposed addends.
      // The goal is to avoid accidentally converting MulNoWrap to the more
      // strict Mul when Mul is not present in the original expression.
      opCode = opCode == KGEN::POC::Mul ? addend.opcode : opCode;
      if (folded.empty()) {
        folded.assign(addend.constant.begin(), addend.constant.end());
        continue;
      }

      // Accumulate the constant part
      for (size_t i = 0; i < folded.size(); i++)
        folded[i] = DTypeValue(
            addend.constant[i].getIntVal() + folded[i].getIntVal(), dtype);
    }

    if (numOnes > 0) {
      APSInt oneToAdd(APInt(dtype.getWidthInBits(nullptr), numOnes),
                      dtype.isUInt());
      if (folded.empty()) {
        folded.assign(simdSize, DTypeValue(oneToAdd, dtype));
      } else {
        for (size_t i = 0; i < folded.size(); i++)
          folded[i] = DTypeValue(oneToAdd + folded[i].getIntVal(), dtype);
      }
    }
    // FIXME: make sure not to fold index type when we shouldn't.
    assert(!folded.empty());

    newOperands.push_back(ParamOperatorAttr::get(
        opCode, {nonConstant, SIMDAttr::get(folded, simdType)}));
  }

  if (newOperands.size() == 1)
    return newOperands[0];

  return ParamOperatorAttr::get(POC::Add, newOperands);
}

static Attribute simplifyGenericMul(SmallVectorImpl<TypedAttr> &operands,
                                    POC opcode) {
  if (auto result = simplifyAssocOp(
          opcode, operands, false,
          std::make_tuple(
              /*folder*/ [](APSInt lhs, APSInt rhs) { return lhs * rhs; },
              /*idCst*/ [](APSInt cst) { return cst.isOne(); },
              /*dstCst*/ [](APSInt cst) { return cst.isZero(); }),
          std::make_tuple(
              /*folder*/ [](APFloat lhs, APFloat rhs) { return lhs * rhs; },
              /*idCst*/ [](APFloat cst) { return cst.isExactlyValue(1.0); },
              /*dstCst*/ [](APFloat cst) { return cst.isZero(); }),
          std::make_tuple(
              /*folder*/ [](bool lhs, bool rhs) { return lhs && rhs; },
              /*idCst*/ [](bool cst) { return cst; },
              /*dstCst*/ [](bool cst) { return !cst; })))
    return result;

  // We always build a sum-of-products representation, so if we see an addition
  // as a subexpr, we need to pull it out: (a+b)*c*d ==> (a*c*d + b*c*d).
  for (size_t i = 0, e = operands.size(); i != e; ++i) {
    if (auto addSubExpr = dyn_castPE(POC::Add, operands[i])) {
      // Pull the `c*d` operands out - it is whatever operands remain after
      // removing the `(a+b)` term.
      operands.erase(operands.begin() + i);

      // Build each add operand.
      SmallVector<TypedAttr> addOperands;
      for (auto addOperand : addSubExpr.getOperands()) {
        operands.push_back(addOperand);
        addOperands.push_back(ParamOperatorAttr::get(opcode, operands));
        operands.pop_back();
      }
      // Canonicalize and form the add expression.
      return ParamOperatorAttr::get(POC::Add, addOperands);
    }
  }

  return {};
}

static Attribute simplifyAnd(SmallVectorImpl<TypedAttr> &operands,
                             SIMDType resultType) {
  // The fold covers the flatten, dedup, sort and True/False handling below for
  // a scalar-bool AND, and also merges identity classes.
  if (isScalarOf<KGENDType::kBool>(resultType))
    return foldBoolConjunction(operands);
  return simplifyAssocOp(
      POC::And, operands, true,
      std::make_tuple(
          /*folder*/ [](APSInt lhs, APSInt rhs) { return lhs & rhs; },
          /*idCst*/ [](APSInt cst) { return cst.isAllOnes(); },
          /*dstCst*/ [](APSInt cst) { return cst.isZero(); }),
      std::make_tuple(
          /*folder*/ [](bool lhs, bool rhs) { return lhs && rhs; },
          /*idCst*/ [](bool cst) { return cst; },
          /*dstCst*/ [](bool cst) { return !cst; }));
}

static Attribute simplifyOr(SmallVectorImpl<TypedAttr> &operands) {
  return simplifyAssocOp(
      POC::Or, operands, true,
      std::make_tuple(
          /*folder*/ [](APSInt lhs, APSInt rhs) { return lhs | rhs; },
          /*idCst*/ [](APSInt cst) { return cst.isZero(); },
          /*dstCst*/ [](APSInt cst) { return cst.isAllOnes(); }),
      std::make_tuple(
          /*folder*/ [](bool lhs, bool rhs) { return lhs || rhs; },
          /*idCst*/ [](bool cst) { return !cst; },
          /*dstCst*/ [](bool cst) { return cst; }));
}

static Attribute simplifyXor(SmallVectorImpl<TypedAttr> &operands) {
  return simplifyAssocOp(
      POC::Xor, operands, false,
      std::make_tuple(
          /*folder*/ [](APSInt lhs, APSInt rhs) { return lhs ^ rhs; },
          /*idCst*/ [](APSInt cst) { return cst.isZero(); },
          /*dstCst*/ [](APSInt) { return false; }),
      std::make_tuple(
          /*folder*/ [](bool lhs, bool rhs) { return (bool)(lhs ^ rhs); },
          /*idCst*/ [](bool cst) { return !cst; },
          /*dstCst*/ [](bool) { return false; }));
}

/// Returns true if the integer is at its max value.
static bool intIsMaxValue(const APSInt &value) {
  return value.isSigned() ? value.isMaxSignedValue() : value.isMaxValue();
}

/// Returns true if the integer is at its min value.
static bool intIsMinValue(const APSInt &value) {
  return value.isSigned() ? value.isMinSignedValue() : value.isMinValue();
}

static Attribute simplifyMax(SmallVectorImpl<TypedAttr> &operands) {
  Attribute maybeConstAttr = simplifyAssocOp(
      POC::Max, operands, true,
      std::make_tuple(
          /*folder*/ [](APSInt lhs,
                        APSInt rhs) { return lhs > rhs ? lhs : rhs; },
          /*idCst*/ [&](APSInt cst) { return intIsMinValue(cst); },
          /*dstCst*/ [&](APSInt cst) { return intIsMaxValue(cst); }));
  if (maybeConstAttr)
    return maybeConstAttr;

  // Add folding rule: max(a*x, a*y) --> a*max(x, y)
  SIMDAttr commonFactor;
  for (TypedAttr operand : operands) {
    // Operand must be a product.
    auto mulAttr = dyn_castPE(POC::MulNoWrap, operand);
    if (!mulAttr)
      return {};

    // The product must end with a constant integer attribute, which (if
    // present) will be canonicalized to be in the back
    auto factor = sugarDynCast<SIMDAttr>(mulAttr.getOperands().back());
    if (!factor)
      return {};

    if (!commonFactor) {
      commonFactor = factor;
      continue;
    }

    // Else we have a common factor from previous operand, the new factor must
    // match it.
    if (commonFactor != factor)
      return {};

    // At this point, the invariant is `operand` is a product that ends with a
    // constant integer, which matches for all previous `operand`s.
  }

  // New operands with the common factor dropped from the end of each product.
  SmallVector<TypedAttr> newOperands;
  for (TypedAttr operand : operands) {
    auto mulAttr = dyn_castPE(POC::MulNoWrap, operand);

    // If the product has the form `x * commonFactor`, the new operand is `x`.
    size_t numOperands = mulAttr.getNumOperands();
    if (numOperands == 2) {
      newOperands.push_back(mulAttr.getOperand(0));
    } else {
      auto newOperand = ParamOperatorAttr::get(
          mulAttr.getOpcode(), mulAttr.getOperands().slice(0, numOperands - 1));
      newOperands.push_back(newOperand);
    }
  }
  auto newMax = ParamOperatorAttr::get(POC::Max, newOperands);
  auto product = ParamOperatorAttr::get(POC::MulNoWrap, {newMax, commonFactor});
  return product;
}

static Attribute simplifyMin(SmallVectorImpl<TypedAttr> &operands) {
  return simplifyAssocOp(
      POC::Min, operands, true,
      std::make_tuple(
          /*folder*/ [](APSInt lhs,
                        APSInt rhs) { return lhs < rhs ? lhs : rhs; },
          /*idCst*/ [&](APSInt cst) { return intIsMaxValue(cst); },
          /*dstCst*/ [&](APSInt cst) { return intIsMinValue(cst); }));
}

/// Given a binary function, if the two operands are known constant integers,
/// use the specified fold functions to compute the result.
template <typename... OpFns>
static Attribute foldBinaryOp(ArrayRef<TypedAttr> operands, OpFns &&...ops) {
  assert(operands.size() == 2 && "binary operator always has two operands");

  TypedAttr resultConstant;
  if (auto lhs = sugarDynCast<SIMDAttr>(operands[0]))
    if (auto rhs = sugarDynCast<SIMDAttr>(operands[1]))
      resultConstant = foldSIMDOp({lhs, rhs}, std::forward<OpFns>(ops)...);

  return resultConstant;
}

/// Folds constants given a comparison function that returns bool.  The client
/// must handle signedness etc.
static SIMDAttr foldCompareOp(TypedAttr lhs, TypedAttr rhs, POC opcode) {
  if (auto lhsInt = sugarDynCast<SIMDAttr>(lhs))
    if (auto rhsInt = sugarDynCast<SIMDAttr>(rhs))
      return foldSIMDCmp(toCmpPredicate(opcode), FoldValues({lhsInt, rhsInt}),
                         nullptr)
          .getAttr<SIMDAttr>();

  return {};
}

static SymbolRefAttr getOptionalTypeSymbolRef(Type type) {
  if (auto structIfaceType = dyn_cast<StructTypeInterface>(type))
    return structIfaceType.getSymbolRef();
  if (auto typeValueType = dyn_cast<TypeValueType>(type)) {
    TypedAttr typeRef = typeValueType.getTypeValue();
    if (auto genRef = dyn_cast<TypeGeneratorRefAttr>(typeRef))
      return genRef.getSymbol();
    else if (auto instRef = dyn_cast<TypeInstanceRefAttr>(typeRef))
      return instRef.getSymbol();
  }
  return {};
}

static Type getTypeValueAsType(TypedAttr a) {
  if (auto tp = dyn_cast<TypeParamAttr>(a))
    return tp.getTypeValue();
  if (auto ref = dyn_cast<ParamDeclRefAttr>(a))
    return ParamType::get(ref);
  return {};
}

namespace {
/// One operand of an identity comparison, memoizing what the comparison learns
/// about it so that comparing it against many others costs one canonicalization
/// and one scan of each kind rather than one per pair.
///
/// Only the canonical form is computed up front, since the first rule always
/// needs it. The rest waits until a rule asks: the rules short-circuit, so two
/// symbolic operands settle without walking a tree at all.
class IdentityOperand {
public:
  explicit IdentityOperand(TypedAttr attr)
      : canonical(getCanonicalAttr(attr)),
        value(canonical, /*target=*/nullptr) {}

  TypedAttr getCanonical() const { return canonical; }

  /// Whether an unknown value sits anywhere in the tree.
  bool hasUnknown() { return value.hasUnknown(); }

  /// Whether the value is fully evaluated, holding no expression node that
  /// could still turn into something else.
  bool isSimpleConstant() {
    if (!simpleConstant)
      simpleConstant = ParameterAttr::isSimpleConstant(canonical);
    return *simpleConstant;
  }

  PreparedConstant &getValue() { return value; }

  /// The type this operand denotes, null where it denotes something else.
  Type getTypeValue() {
    if (!typeValue)
      typeValue = getTypeValueAsType(stripIdentityWrappers(canonical));
    return *typeValue;
  }
  Type getCanonicalTypeValue() {
    if (!canonicalTypeValue)
      canonicalTypeValue = getCanonicalType(getTypeValue());
    return *canonicalTypeValue;
  }

  /// The struct symbol this operand's type value names, null where it names no
  /// struct. Only meaningful for a type parameter, which the nominality rule
  /// reads unstripped -- a different question from `getTypeValue` above.
  bool isTypeParam() { return static_cast<bool>(getTypeParam()); }
  SymbolRefAttr getStructRef() {
    if (!structRef) {
      TypeParamAttr typeParam = getTypeParam();
      structRef = typeParam ? getOptionalTypeSymbolRef(typeParam.getTypeValue())
                            : SymbolRefAttr();
    }
    return *structRef;
  }

private:
  TypeParamAttr getTypeParam() {
    if (!typeParam)
      typeParam = dyn_cast<TypeParamAttr>(canonical);
    return *typeParam;
  }

  TypedAttr canonical;
  PreparedConstant value;

  /// Null until asked for.
  std::optional<bool> simpleConstant;
  std::optional<Type> typeValue;
  std::optional<Type> canonicalTypeValue;
  std::optional<TypeParamAttr> typeParam;
  std::optional<SymbolRefAttr> structRef;
};
} // namespace

/// Decide whether two parameter values denote the same value, returning nullopt
/// if the question cannot be settled. This is the pairwise half of
/// `#kgen.param.identical`'s fold.
static std::optional<bool> decideParamIdentical(IdentityOperand &lhs,
                                                IdentityOperand &rhs);

/// Fold a lane-wise `eq`. The operands are numeric and the result is per-lane,
/// so this is only ever about comparing numbers. Both operands may be null, and
/// this returns null if no folding is possible.
static TypedAttr foldSIMDEquality(TypedAttr lhs, TypedAttr rhs) {
  // This depends on pointer comparison, so be sure to strip all sugar.
  lhs = getCanonicalAttr(lhs);
  rhs = getCanonicalAttr(rhs);

  // Both constants: compare them.  `foldCompareOp` handles the index-width
  // truncation and float cases, and declines when the answer would depend on a
  // target that is not known yet.
  if (isa<SIMDAttr>(lhs) && isa<SIMDAttr>(rhs))
    return foldCompareOp(lhs, rhs, POC::EQ);

  // One expression compared against itself is equal in every lane -- except for
  // floats, where it may be NaN, and for an unknown, which carries no number
  // for even a self-comparison to be about.
  if (lhs == rhs) {
    if (auto simdTy = sugarDynCast<SIMDType>(lhs.getType())) {
      std::optional<KGENDType> dtype = simdTy.getResolvedDType();
      if (dtype && dtype->isIntLike() && !containsUnknownValue(lhs))
        return splatIntLiteralToSIMD(
            true, SIMDType::get(simdTy.getSize(), KGENDType::kBool));
    }
    return {};
  }

  // Anything else stays an unfolded `eq`.
  return {};
}

static Attribute simplifyShl(SmallVectorImpl<TypedAttr> &operands) {
  // Canonicalize `x << cst` => `x * (1<<cst)` to compose correctly with
  // add/mul canonicalization (also handles constant folding).
  if (auto rhs = sugarDynCast<SIMDAttr>(operands[1])) {
    int64_t width = rhs.getType().getResolvedDType()->getWidthInBits(nullptr);
    assert(width > 0 && "unresolved dtype");

    // NOTE: This is correct even for index types because an overlong shift will
    // turn the result to zero.
    if (llvm::all_of(rhs.getValues(), [width](const DTypeValue &v) {
          return v.getData().getZExtValue() >= static_cast<uint64_t>(width);
        })) {
      return splatIntLiteralToSIMD(0, rhs.getType());
    }

    SmallVector<DTypeValue> rhsCst =
        llvm::map_to_vector(rhs.getValues(), [width](const DTypeValue &v) {
          auto rhsCst = APInt::getOneBitSet(width, v.getData().getZExtValue());
          return DTypeValue(rhsCst, v.getDType());
        });

    return ParamOperatorAttr::get(POC::Mul, operands[0],
                                  SIMDAttr::get(rhsCst, rhs.getType()));
  }
  return {};
}

static Attribute simplifyShr(SmallVectorImpl<TypedAttr> &operands) {
  if (auto rhs = sugarDynCast<SIMDAttr>(operands[1]))
    if (isAllIntLikeZero(rhs))
      return operands[0]; // `x >> 0 = x`.
  // TODO: 0 >> x, -1 >>> x

  // FIXME: Must care about high bits.
  return foldBinaryOp(operands,
                      [](APSInt lhs, APSInt rhs) -> std::optional<APSInt> {
                        if (rhs.uge(lhs.getBitWidth()))
                          return std::nullopt;

                        return lhs >> rhs.getZExtValue();
                      });
}

/// Tracks the operands of MulNoWrap in a form which allows easy simplification.
namespace {
struct DivOperandInfo {
  // tracks the occurrences of non-integral operands only, e.g. D1
  SmallDenseMap<TypedAttr, size_t> symOccurrences;

  // tracks the coalesced constant terms, e.g. mul_no_wrap(5, 10, D1)
  // this would be 5 * 10 = 50.
  SIMDAttr constant;

  // whether folding of `constant` leads to overflow on the current system
  // OR initialized with wrong attr (only support IntegerAttr and MulNoWrap)
  // OR when dealing with potential expressions which are sufficiently large
  //    as to differ in behavior on 32/64 bit systems
  bool isPoisoned = false;

  // Multiplies `constant` by `num`, checking overflow
  inline void updateConstant(SIMDAttr simdAttr) {
    if (llvm::all_of(simdAttr.getValues(), [](const DTypeValue &v) {
          return v.getData().isZero();
        })) {
      // the power of 0 -- it's always going to be 0!
      constant = cast<SIMDAttr>(
          splatIntLiteralToSIMD(0, cast<SIMDType>(simdAttr.getType())));

      // TODO: think of this more
      isPoisoned = false;
      return;
    }

    SmallVector<DTypeValue> mulResults;
    for (auto [v, c] :
         llvm::zip_equal(simdAttr.getValues(), constant.getValues())) {
      APInt num = v.getData();
      // The result of the current lane.
      bool overflow = false;
      APInt lane = c.getDType().isSInt() ? c.getData().smul_ov(num, overflow)
                                         : c.getData().umul_ov(num, overflow);

      bool isIndex = c.getDType().isIndex() || c.getDType().isUIndex();

      // poison if overflow on the current system OR would overflow on
      // 32 bit system for `index` types
      isPoisoned = isPoisoned || overflow ||
                   (isIndex && (lane.trunc(32).sext(64) != lane));
      mulResults.push_back(DTypeValue(lane, c.getDType()));
    }

    constant = SIMDAttr::get(mulResults, constant.getType());
  }

  /// Construct an Info object using a MulNoWrap operator, or constant
  /// IntegerAttr
  DivOperandInfo(TypedAttr attr) {
    constant = cast<SIMDAttr>(
        splatIntLiteralToSIMD(1, cast<SIMDType>(attr.getType())));

    if (auto constAttr = sugarDynCast<SIMDAttr>(attr)) {
      updateConstant(constAttr);
      return;
    }

    if (auto mulAttr = dyn_castPE(POC::MulNoWrap, attr)) {
      for (TypedAttr numOpAttr : mulAttr.getOperands()) {
        if (auto constAttr = sugarDynCast<SIMDAttr>(numOpAttr)) {
          updateConstant(constAttr);
        } else {
          ++symOccurrences[numOpAttr];
        }
      }
      return;
    }

    if (auto declAttr = sugarDynCast<KGEN::ParamDeclRefAttr>(attr)) {
      ++symOccurrences[declAttr];
      return;
    }

    if (auto castAttr = sugarDynCast<KGEN::CastFromBuiltinAttr>(attr);
        castAttr && sugarIsa<KGEN::ParamDeclRefAttr>(castAttr.getArg())) {
      ++symOccurrences[castAttr];
      return;
    }

    // Not supported attr
    isPoisoned = true;
  }

  /// Create a new MulNoWrap expression from the info stored. If no symbolic
  /// variables are left, return an IntegerAttr, else return a MulNoWrap
  TypedAttr getExpression() {
    SmallVector<TypedAttr> operands;

    operands.push_back(constant);
    for (auto [operand, occurrences] : symOccurrences)
      operands.append(occurrences, operand);

    if (operands.size() == 1) {
      // Implies `constant` only term
      return constant;
    }

    return ParamOperatorAttr::get(POC::MulNoWrap, operands);
  }

  /// Simplify terms in `numerator` and `denominator` assuming deriving terms
  /// are dividing each other. Mutates operands in place.
  static void simplifyDivInPlace(DivOperandInfo &numerator,
                                 DivOperandInfo &denominator) {
    SmallDenseMap<TypedAttr, size_t> &numeratorOperandOccurrences =
        numerator.symOccurrences;
    SmallDenseMap<TypedAttr, size_t> &denominatorOperandOccurrences =
        denominator.symOccurrences;

    // Emulate cancelling out shared operand(s) by decrementing their
    // occurrences. e.g., for
    //   `mul_no_wrap(D0, D2, D0)` with occurrence mapping `{ D0 : 2, D2 : 1 }`.
    //   `mul_no_wrap(D2, D0, D2)` with occurrence mapping `{ D0 : 1, D2 : 2 }`.
    // the new occurrence mappings are
    //   `{ D0 : 1, D2 : 0 }`.
    //   `{ D0 : 0, D2 : 1 }`.
    for (auto [numOpAttr, occurrences] : numeratorOperandOccurrences) {
      if (size_t denomOccurrences =
              denominatorOperandOccurrences.lookup(numOpAttr)) {
        size_t sharedOccurrences = std::min(occurrences, denomOccurrences);
        numeratorOperandOccurrences[numOpAttr] -= sharedOccurrences;
        denominatorOperandOccurrences[numOpAttr] -= sharedOccurrences;
      }
    }

    // Cancel out the constant terms
    if (isAllIntLikeZero(numerator.constant)) {
      numerator.symOccurrences.clear();
    }
    if (isAllIntLikeZero(denominator.constant)) {
      denominator.symOccurrences.clear();
    }
    if (!isAllIntLikeZero(numerator.constant) &&
        !isAllIntLikeZero(denominator.constant)) {

      SmallVector<DTypeValue> nC, dC;
      for (auto [n, d] : llvm::zip_equal(numerator.constant.getValues(),
                                         denominator.constant.getValues())) {

        const APSInt &nData = n.getData();
        const APSInt &dData = d.getData();
        APSInt gcdTerm(llvm::APIntOps::GreatestCommonDivisor(
                           nData.isNegative() ? -nData : nData,
                           dData.isNegative() ? -dData : dData),
                       nData.isUnsigned());

        // A negative divisor for two negative terms cancels both signs.
        if (nData.isNegative() && dData.isNegative())
          gcdTerm = -gcdTerm;

        nC.push_back(DTypeValue(nData / gcdTerm, n.getDType()));
        dC.push_back(DTypeValue(dData / gcdTerm, d.getDType()));
      }

      numerator.constant = SIMDAttr::get(nC, numerator.constant.getType());
      denominator.constant = SIMDAttr::get(dC, denominator.constant.getType());
    }
  }
};

} // namespace

/// If the numerator is an `Add(t1, t2, ...)` and the denominator cleanly
/// divides every term, distribute the division across the sum and reduce the
/// denominator to 1. Returns true on success.
///
/// Without this, `(a*b*K + c*K) / K` gets stuck because `mul_no_wrap`
/// distributes over `Add` during simplification, leaving a sum whose shared
/// factor `K` can't be pulled back out of the `Div` folder.
static bool tryDistributeDivOverAdd(SmallVectorImpl<TypedAttr> &operands) {
  assert(operands.size() == 2 && "div has exactly two operands");

  ParamOperatorAttr addAttr = dyn_castPE(POC::Add, operands[0]);
  if (!addAttr)
    return false;

  TypedAttr denominatorAttr = operands[1];
  SmallVector<TypedAttr> quotients;
  quotients.reserve(addAttr.getOperands().size());
  for (TypedAttr term : addAttr.getOperands()) {
    DivOperandInfo numInfo(term);
    DivOperandInfo denomInfo(denominatorAttr);
    if (numInfo.isPoisoned || denomInfo.isPoisoned)
      return false;

    DivOperandInfo::simplifyDivInPlace(numInfo, denomInfo);

    // Only distribute if this term fully cancels the denominator.
    auto denomConst = sugarDynCast<SIMDAttr>(denomInfo.getExpression());
    if (!denomConst || !isAllIntLikeOne(denomConst))
      return false;

    quotients.push_back(numInfo.getExpression());
  }

  operands[0] = ParamOperatorAttr::get(POC::Add, quotients);
  operands[1] =
      splatIntLiteralToSIMD(1, cast<SIMDType>(denominatorAttr.getType()));
  return true;
}

/// Simplify division operands by cancelling out shared elements within
/// numerator and denominator products, e.g., `(a*b)/(b*b) --> a/b`
static void simplifyDivOperands(SmallVectorImpl<TypedAttr> &operands) {
  // Only simplify integer division.
  KGENDType dtype = *(cast<SIMDType>(operands[0].getType()).getResolvedDType());
  if (!dtype.isSInt() && !dtype.isUInt())
    return;

  if (tryDistributeDivOverAdd(operands))
    return;

  TypedAttr &numeratorAttr = operands[0];
  TypedAttr &denominatorAttr = operands[1];

  // Build mapping from each MulNoWrap op operand to the number of its
  // occurrences, e.g., for `mul_no_wrap(D0, 42, D0)`, we build the mapping `{
  // D0 : 2}, constant: 42`
  DivOperandInfo numeratorInfo = DivOperandInfo(numeratorAttr);
  DivOperandInfo denominatorInfo = DivOperandInfo(denominatorAttr);

  // Poisoning: implies overflow in folding of constant @ precision of int64_t:
  //     e.g. mul_no_wrap(1e18, 1e18, D1) --> 1e90
  // Or numerator/denominator is is not a MulNoWrap or an IntegerAttr
  if (numeratorInfo.isPoisoned || denominatorInfo.isPoisoned)
    return;

  DivOperandInfo::simplifyDivInPlace(numeratorInfo, denominatorInfo);

  operands[0] = numeratorInfo.getExpression();
  operands[1] = denominatorInfo.getExpression();
}

static Attribute simplifyDiv(SmallVectorImpl<TypedAttr> &operands) {
  simplifyDivOperands(operands);

  // Implement support for identities like `x/1 = x` and guard against `x/0`
  if (auto rhs = sugarDynCast<SIMDAttr>(operands[1])) {
    if (isAllIntLikeOne(rhs))
      return operands[0];
    if (isAllIntLikeZero(rhs))
      return {};
  }

  return foldBinaryOp(
      operands,
      [](APSInt lhs, APSInt rhs) -> std::optional<APSInt> {
        if (rhs.isZero())
          return std::nullopt;
        return lhs / rhs;
      },
      [](APFloat lhs, APFloat rhs) { return lhs / rhs; },
      [](bool lhs, bool rhs) -> std::optional<bool> {
        if (!rhs)
          return std::nullopt;
        return lhs;
      });
}

static llvm::APInt ceilSDiv(const llvm::APInt &a, const llvm::APInt &b) {
  assert(!b.isZero() && "Division by zero!");
  llvm::APInt q = a.sdiv(b);
  llvm::APInt r = a.srem(b);
  if (!r.isZero() && ((a.isNegative() == b.isNegative())))
    q += llvm::APInt(a.getBitWidth(), 1);
  return q;
}

static llvm::APInt ceilUDiv(const llvm::APInt &a, const llvm::APInt &b) {
  assert(!b.isZero() && "Division by zero!");
  return (a + b - llvm::APInt(a.getBitWidth(), 1)).udiv(b);
}

static Attribute simplifyCeilDiv(SmallVectorImpl<TypedAttr> &operands) {
  simplifyDivOperands(operands);

  // Implement support for identities like `x/1 = x` and guard against `x/0`
  if (auto rhs = sugarDynCast<SIMDAttr>(operands[1])) {
    if (isAllIntLikeOne(rhs))
      return operands[0];
    if (isAllIntLikeZero(rhs))
      return {};
  }

  return foldBinaryOp(
      operands,
      [](APFloat lhs, APFloat rhs) -> APFloat {
        auto div = lhs / rhs;
        div.roundToIntegral(APFloat::rmTowardPositive);
        return div;
      },
      [](APSInt lhs, APSInt rhs) -> std::optional<APSInt> {
        // Integer division by zero is UB - don't fold.
        if (rhs.isZero())
          return std::nullopt;
        return APSInt(lhs.isSigned() ? ceilSDiv(lhs, rhs) : ceilUDiv(lhs, rhs),
                      lhs.isSigned());
      });
}

static Attribute simplifyFloorDiv(SmallVectorImpl<TypedAttr> &operands) {
  simplifyDivOperands(operands);

  // Implement support for identities like `x/1 = x` and guard against `x/0`
  if (auto rhs = sugarDynCast<SIMDAttr>(operands[1])) {
    if (isAllIntLikeOne(rhs))
      return operands[0];
    if (isAllIntLikeZero(rhs))
      return {};
  }

  return foldBinaryOp(
      operands,
      [](APFloat lhs, APFloat rhs) -> APFloat {
        auto div = lhs / rhs;
        div.roundToIntegral(APFloat::rmTowardNegative);
        return div;
      },
      [](APSInt lhs, APSInt rhs) -> std::optional<APSInt> {
        // Integer division by zero is UB - don't fold.
        if (rhs.isZero())
          return std::nullopt;
        APSInt div = lhs / rhs;
        if (lhs.isUnsigned())
          return div;
        // int div = lhs / rhs;
        // return div * rhs == lhs ? div : div - ((lhs < 0) ^ (rhs < 0));
        int xorOp = (lhs < 0) ^ (rhs < 0);
        return APSInt(div * rhs == lhs ? div : div - xorOp,
                      /*isUnsigned=*/false);
      });
}

static Attribute simplifyMod(SmallVectorImpl<TypedAttr> &operands) {
  TypedAttr lhs = operands[0];
  TypedAttr rhs = operands[1];

  // Check whether `x` is a multiple of `y`, only for simple cases.
  auto isMultipleOf = [](TypedAttr x, TypedAttr y) {
    if (x == y)
      return true;

    ArrayRef<TypedAttr> xProductOperands;
    if (auto mulAttr = dyn_castPE(POC::Mul, x))
      xProductOperands = mulAttr.getOperands();
    if (auto mulAttr = dyn_castPE(POC::MulNoWrap, x))
      xProductOperands = mulAttr.getOperands();
    return llvm::is_contained(xProductOperands, y);
  };
  auto simdType = cast<SIMDType>(rhs.getType());
  // Add folding rule `(n * x) % x = 0` for `x` of integer type.
  if (simdType.getResolvedDType()->isIntLike() && isMultipleOf(lhs, rhs))
    return splatIntLiteralToSIMD(0, simdType);

  // Implement support for identities like `x%1 = 0`
  if (auto rhs = sugarDynCast<SIMDAttr>(operands[1])) {
    if (isAllIntLikeOne(rhs))
      return splatIntLiteralToSIMD(0, rhs.getType());
    if (isAllIntLikeZero(rhs))
      return {};
  }

  return foldBinaryOp(operands,
                      [](APSInt lhs, APSInt rhs) -> std::optional<APSInt> {
                        if (rhs.isZero())
                          return std::nullopt;
                        return lhs % rhs;
                      });
}

/// A lane-wise `eq` is the same proposition as `#kgen.param.identical` exactly
/// when it answers one scalar bool over an int-like dtype. Floats are excluded:
/// IEEE equality is not identity (`+0.0` vs `-0.0`, NaN). A wider integer `eq`
/// stays lane-wise, because `identical` cannot represent a per-lane result.
static bool isIdentityEQType(Type type) {
  auto simdType = sugarDynCast<SIMDType>(type);
  if (!simdType)
    return false;
  std::optional<KGENDType> dtype = simdType.getResolvedDType();
  std::optional<int64_t> size = simdType.getResolvedSize();
  return dtype && dtype->isIntLike() && size == 1;
}

static Attribute simplifyEQ(SmallVectorImpl<TypedAttr> &operands) {
  if (isIdentityEQType(operands[0].getType()))
    return ParamIdenticalAttr::get(operands);

  // Make sure parameters are ordered correctly, which also matters if they
  // don't fold.
  llvm::stable_sort(operands, ParameterAttr::compare);
  return foldSIMDEquality(operands[0], operands[1]);
}

/// Simplify the < and <= operations.
static Attribute
simplifyRelationalCompare(POC opcode, SmallVectorImpl<TypedAttr> &operands) {
  auto rhs = sugarDynCast<SIMDAttr>(operands[1]);
  auto lhs = sugarDynCast<SIMDAttr>(operands[0]);

  auto simdType = sugarCast<SIMDType>(operands[0].getType());
  std::optional<KGENDType> dtypeOr = simdType.getResolvedDType();
  // Should we generalize the pattern to float DType as well?
  if (dtypeOr.has_value() && dtypeOr->isIntLike()) {
    // TODO: this probably does not handle target dependent types correctly.
    auto isAllMaxValue = [](SIMDAttr val) {
      return llvm::all_of(val.getValues(), [](const DTypeValue &v) {
        return v.getDType().isIntLike() && intIsMaxValue(v.getIntVal());
      });
    };

    if (rhs && !lhs) {
      // If this is a `(le x, RHS)` and RHS is a constant, canonicalize to `lt`.
      if (opcode == POC::LE) {
        if (isAllMaxValue(rhs)) { // x <= 127 --> TRUE.
          auto retType = SIMDType::get(simdType.getSize(), KGENDType::kBool);
          return splatIntLiteralToSIMD(true, retType);
        }

        SmallVector<DTypeValue> values =
            llvm::map_to_vector(rhs.getValues(), [](const DTypeValue &v) {
              return DTypeValue(v.getIntVal() + 1, v.getDType());
            });

        return ParamOperatorAttr::get(POC::LT, operands[0],
                                      SIMDAttr::get(values, rhs.getType()));
      }
      // If this is (x < MAXCST) canonicalize to (x != MAXCST).
      if (isAllMaxValue(rhs))
        return ParamOperatorAttr::getNE(operands[0], rhs);
    }

    if (lhs && !rhs) {
      // (le cst, x) -> !(lt x, cst)
      if (opcode == POC::LE)
        return ParamOperatorAttr::getNot(
            ParamOperatorAttr::get(POC::LT, operands[1], operands[0]));
      // (lt cst, x) -> !(le x, cst)
      return ParamOperatorAttr::getNot(
          ParamOperatorAttr::get(POC::LE, operands[1], operands[0]));
    }
  }

  if (opcode == POC::LT)
    return foldCompareOp(operands[0], operands[1], POC::LT);
  assert(opcode == POC::LE);
  return foldCompareOp(operands[0], operands[1], POC::LE);
}

static Attribute simplifyHasFeature(SmallVectorImpl<TypedAttr> &operands) {
  auto target = sugarDynCast<TargetParamAttr>(operands[0]);
  auto feature = sugarDynCast<StringAttr>(operands[1]);
  if (!target || !feature)
    return {};

  // An unrecognized name silently evaluates to false, hiding spelling bugs.
  // Warn -- the boolean below is still correct. No location is available when
  // folding, matching LLVM's own -mattr warning. Warn once per name to avoid
  // repeats across identical folds.
  StringRef name = feature.strref();
  if (!M::isKnownTargetFeature(name, target.getTarget().getTripleStr())) {
    static llvm::sys::SmartMutex<true> warnedMutex;
    static llvm::StringSet<> warned;
    bool firstTime;
    {
      llvm::sys::SmartScopedLock<true> lock(warnedMutex);
      firstTime = warned.insert(name).second;
    }
    if (firstTime) {
      mlir::emitWarning(UnknownLoc::get(target.getContext()))
          << "'" << name
          << "' is not a recognized target feature name; this check always "
             "evaluates to false";
    }
  }

  return Builder(target.getContext())
      .getBoolAttr(target.getTarget().hasFeature(feature));
}

static Attribute simplifyTargetGetField(SmallVectorImpl<TypedAttr> &operands,
                                        Type &resultType) {
  auto target = sugarDynCast<TargetParamAttr>(operands[0]);
  auto field = sugarDynCast<StringAttr>(operands[1]);
  if (!field)
    return {};

  Builder b(field.getContext());
  if (llvm::is_contained<StringRef>({"triple", "triple_arch", "os", "arch",
                                     "endianness", "stdlib_plugin"},
                                    field))
    resultType = b.getType<StringType>();
  else
    resultType = b.getType<IndexType>();

  if (!target)
    return {};

  if (field.getValue() == "triple") {
    return StringAttr::get(target.getTarget().getTriple().getTriple(),
                           resultType);
  }
  if (field.getValue() == "triple_arch") {
    // The canonical arch name rather than the raw triple component, so that
    // spellings LLVM treats as equivalent ("arm64"/"aarch64", "i686"/"i386",
    // "armv7"/"arm") collapse to a single value callers can compare against.
    const llvm::Triple &triple = target.getTarget().getTriple();
    return StringAttr::get(llvm::Triple::getArchTypeName(triple.getArch()),
                           resultType);
  }
  if (field.getValue() == "os")
    return StringAttr::get(target.getTarget().getOS(), resultType);
  if (field.getValue() == "arch")
    return StringAttr::get(target.getTarget().getArch(), resultType);
  if (field.getValue() == "simd_bit_width")
    return b.getIndexAttr(target.getTarget().getSimdBitWidth());
  if (field.getValue() == "index_bit_width")
    return b.getIndexAttr(target.getTarget().resolveIndexBitWidth());
  if (field.getValue() == "stdlib_plugin")
    return StringAttr::get(target.getTarget().getStdlibPlugin(), resultType);
  if (field.getValue() == "endianness") {
    return StringAttr::get(
        target.getTarget().getTriple().isLittleEndian() ? "little" : "big",
        resultType);
  }
  return {};
}

/// Narrows a data layout query's type operand to a type constant, or returns
/// null. Extensions, casts and rebinds only change a type value's trait view,
/// so its layout is the wrapped type's; without stripping them a closure
/// whose type is extended never folds.
static TypeParamAttr getLayoutTypeConstant(TypedAttr type) {
  return sugarDynCast<TypeParamAttr>(
      stripIdentityWrappers(SugarAttr::strip(type)));
}

/// Simplifies a `get_sizeof` operator. Try to narrow the operand to a type
/// constant. If it does, query its data layout.
static Attribute simplifyGetSizeOf(SmallVectorImpl<TypedAttr> &operands,
                                   Type &resultType) {
  auto indexTy = SIMDType::getScalarIndexType(operands[0].getContext());
  if (!resultType)
    resultType = indexTy;

  auto typeCst = getLayoutTypeConstant(operands[0]);
  auto target = sugarDynCast<TargetParamAttr>(operands[1]);
  if (!typeCst || !target)
    return {};
  // The alloc size (store size rounded up to the ABI alignment) gives 'sizeof'
  // semantics in C: it is the stride between adjacent array elements.
  std::optional<int64_t> size = DataLayoutInterface::getTypeAllocSize(
      target.getTarget(), typeCst.getMlirType());
  if (!size)
    return {};

  return SIMDAttr::get(uint64_t(*size), indexTy);
}

/// Simplifies a `get_alignof` operator. Try to narrow the operand to a type
/// constant. If it does, query its data layout.
static Attribute simplifyGetAlignOf(SmallVectorImpl<TypedAttr> &operands,
                                    Type &resultType) {
  auto indexTy = SIMDType::getScalarIndexType(operands[0].getContext());
  if (!resultType)
    resultType = indexTy;

  auto typeCst = getLayoutTypeConstant(operands[0]);
  auto target = sugarDynCast<TargetParamAttr>(operands[1]);
  if (!typeCst || !target)
    return {};
  std::optional<int64_t> size = DataLayoutInterface::getTypeABIAlign(
      target.getTarget(), typeCst.getMlirType());
  if (!size)
    return {};

  return SIMDAttr::get(uint64_t(*size), indexTy);
}

// We want data_to_str to maintain a simple invariant without sugar getting in
// the way. Just fix up the sugar here so the stdlib doesn't have to deal with
// it.
static void simplifyDataToStr(MutableArrayRef<TypedAttr> operands) {
  assert(operands.size() == 2);
  auto op1Type = ParamListType::get(operands[0].getType());
  assert(isEqualCanon(operands[1].getType(), op1Type));
  if (operands[1].getType() != op1Type)
    operands[1] = ParamOperatorAttr::getRebind(operands[1], op1Type);
}

static Attribute simplifyApply(ArrayRef<TypedAttr> operands, Type &resultType) {
  TypedAttr func = operands.front();
  operands = operands.drop_front();
  // Take the result type.
  resultType = upbindApplyResult(cast<FuncTypeGeneratorType>(func.getType())
                                     .getBody()
                                     .getValues()
                                     .getResult(0));

  if (auto opExpr = dyn_cast<MLIROpAttr>(func)) {
    // Make the operation real by materializing it into a fake block.
    // HACK: Should we be materializing IR inside an attribute's constructor?
    // Maybe defer this to the interpreter.
    auto block = std::make_unique<Block>();
    SmallVector<Value> fakeOperands;
    auto loc = UnknownLoc::get(func.getContext());
    for (Type type : opExpr.getType().getBody().getArguments())
      fakeOperands.push_back(block->addArgument(type, loc));
    OwningOpRef<Operation *> op = Operation::create(
        loc, {opExpr.getName(), func.getContext()},
        opExpr.getType().getBody().getResults(), fakeOperands,
        opExpr.getAttrs(), /*properties=*/mlir::PropertyRef{});
    block->push_back(*op);
    // Verify the operation. Fail to fold if the operation is invalid. Silence
    // the error, since there is no way to report it.
    mlir::ScopedDiagnosticHandler handler(
        func.getContext(),
        [&](Diagnostic &diag) -> LogicalResult { return success(); });
    if (failed(mlir::verify(*op)))
      return {};
    SmallVector<OpFoldResult> results;
    SmallVector<Attribute> attrs;
    llvm::append_range(attrs, operands);
    if (failed((*op)->fold(attrs, results)))
      return {};
    assert(results.size() == 1 && "expected one operation result");
    if (auto result = llvm::dyn_cast_if_present<Attribute>(results.front()))
      return cast<TypedAttr>(result);
    // If the fold hook returned an operation, just look up the corresponding
    // input.
    return operands[cast<BlockArgument>(cast<Value>(results.front()))
                        .getArgNumber()];
  }

  return {};
}

static TypedAttr simplifyRebind(ArrayRef<TypedAttr> operands, Type resultType) {
  assert(resultType && "rebind requires a result type");
  TypedAttr input = operands.front();
  if (input.getType() == resultType)
    return input;
  if (isa<UnknownAttr>(input))
    return UnknownAttr::get(resultType);

  // If we're rebinding a sugared form to a de-sugared type, just strip sugar.
  // This ensures folding logic is never interrupted by de-sugaring rebinds.
  TypedAttr canonicalInput = getCanonicalAttr(input);
  if (canonicalInput.getType() == resultType)
    return canonicalInput;

  // Fold rebinds of a StructType. Unify metatypes so information is not lost.
  if (auto typeCst = sugarDynCast<TypeParamAttr>(input))
    return TypeParamAttr::get(typeCst.getTypeValue(), typeCst.getMlirType(),
                              resultType);
  // rebind(rebind(x)) => rebind(x)
  if (auto x = ParamOperatorAttr::stripRebind(input); x != input)
    return ParamOperatorAttr::get(POC::Rebind, x, resultType);

  return {};
}

// Returns the op with operands replaced with substitutions with actual values.
// substitutions are automatically added in conditionals with equals.
//
// E.g. given substitutions = {C: 3} calling this on
//  cond(eq(A == 2 and C == 3), f(A, C), g(A, C))
//
// Will become cond(eq(A == 2 and 3 == 3), f(A, 3), g(A, 3))
//
// We are able to apply the substitution `A == 2` for the "then" branch
// Note the substitution from the equal can only be applied to the then branch.
//
// This substitution and walking is done in a recursive manner. The depth
// of this recursion is bound by the initial `depth_left` parameter.
static TypedAttr cloneOperandsWithSubstitution(
    TypedAttr op, const DenseMap<TypedAttr, TypedAttr> &substitutions,
    size_t depth_left) {
  if (substitutions.contains(op))
    return substitutions.at(op);

  if (depth_left <= 0)
    return op;

  auto opParamOperator = sugarDynCast<ParamOperatorAttr>(op);
  if (!opParamOperator)
    return op;

  // Constrain to IntegerAttr substitutions for now
  SmallVector<TypedAttr> newOperands;
  bool hasChanged = false;
  for (TypedAttr oldOperand : opParamOperator.getOperands()) {
    TypedAttr newOperand = cloneOperandsWithSubstitution(
        oldOperand, substitutions, depth_left - 1);
    newOperands.push_back(newOperand);
    hasChanged = hasChanged || (newOperand != oldOperand);
  }

  // No changes
  if (!hasChanged)
    return opParamOperator;

  auto result =
      ParamOperatorAttr::get(opParamOperator.getOpcode(), newOperands);
  return result;
}

static TypedAttr simplifyCond(MutableArrayRef<TypedAttr> operands) {
  // FIXME: make sure the cond operand is passed in as scalar<bool> when it is
  // created instead of implicit convert here!!!
  if (!sugarIsa<SIMDType>(operands[0].getType()))
    operands[0] = CastFromBuiltinAttr::get(operands[0]);

  // An ill-formed cond expression, refuse to fold.
  if (!isScalarOf<KGENDType::kBool>(operands[0].getType()))
    return {};

  TypedAttr condAttr = operands[0];
  TypedAttr thenAttr = operands[1];
  TypedAttr elseAttr = operands[2];
  if (thenAttr == elseAttr)
    return thenAttr;

  // cond(A != B, A, B) == A
  //
  // But A != B is represented as Xor(A == B, true)
  if (auto xorAttr = dyn_castPE(POC::Xor, condAttr)) {
    auto equality = getIdentityProposition(xorAttr.getOperand(0));
    auto simdAttr = sugarDynCast<SIMDAttr>(xorAttr.getOperand(1));
    if (equality && simdAttr && isAllIntLikeOne(simdAttr) &&
        equality->first == thenAttr && equality->second == elseAttr)
      return thenAttr;
  }

  // cond(A == B, B, A) == A
  if (auto equality = getIdentityProposition(condAttr)) {
    TypedAttr lhsEq = equality->first;
    TypedAttr rhsEq = equality->second;
    if (thenAttr == rhsEq && elseAttr == lhsEq)
      return elseAttr;

    bool rhsEqAsCst = sugarIsa<SIMDAttr>(rhsEq);
    bool lhsEqAsCst = sugarIsa<SIMDAttr>(lhsEq);

    // If in form cond(A == 5, f(A, ...), ...)
    // Substitute all occurrences of A in the then branch with '5' up to
    // `MAX_RECURSION_DEPTH`
    const static size_t maxRecursionDepth = 3;
    if (rhsEqAsCst && !lhsEqAsCst) {
      DenseMap<TypedAttr, TypedAttr> substitutions = {{lhsEq, rhsEq}};
      TypedAttr newThenAttr = cloneOperandsWithSubstitution(
          thenAttr, substitutions, maxRecursionDepth);
      if (newThenAttr != thenAttr)
        return ParamOperatorAttr::get(POC::Cond,
                                      {condAttr, newThenAttr, elseAttr});
    }
  }

  // cond(X, false, X) == X
  if (auto then = sugarDynCast<SIMDAttr>(thenAttr))
    if (isAllIntLikeZero(then) && condAttr == elseAttr)
      return thenAttr;

  if (auto c = sugarDynCast<SIMDAttr>(condAttr)) {
    if (isAllIntLikeOne(c))
      return thenAttr;
    if (isAllIntLikeZero(c))
      return elseAttr;
    return {};
  }

  // Some scalar Boolean conditionals fold into a `prop_chain`.
  if (!isScalarOf<KGENDType::kBool>(thenAttr.getType()))
    return {};
  auto isBool = [](TypedAttr attr, bool value) {
    auto simd = sugarDynCast<SIMDAttr>(attr);
    return simd && (value == simd.getAsBool());
  };
  if (isBool(elseAttr, false) || isEqualCanon(elseAttr, condAttr))
    return PropositionChainAttr::get(PropositionChainKind::And,
                                     {condAttr, thenAttr});
  if (isBool(thenAttr, true) || isEqualCanon(thenAttr, condAttr))
    return PropositionChainAttr::get(PropositionChainKind::Or,
                                     {condAttr, elseAttr});
  if (isBool(thenAttr, false))
    return PropositionChainAttr::get(
        PropositionChainKind::And,
        {ParamOperatorAttr::getNot(condAttr), elseAttr});
  if (isBool(elseAttr, true))
    return PropositionChainAttr::get(
        PropositionChainKind::Or,
        {ParamOperatorAttr::getNot(condAttr), thenAttr});
  return {};
}

static TypedAttr simplifyPtrBitcast(ArrayRef<TypedAttr> operands,
                                    Type resultType) {
  if (operands.front().getType() == resultType)
    return operands.front();
  if (auto ptr = sugarDynCast<PointerAttr>(operands.front()))
    return PointerAttr::get(ptr.getAddr(), resultType);
  return {};
}

static TypedAttr simplifyLoadFromMem(ArrayRef<TypedAttr> operands,
                                     Type resultType) {
  TypedAttr ptrValue = operands.front();

  // If we get a PointerAttr, then it must not be mapped to any persistent
  // memory. There is nothing we can ever do with it. Return a UninitMemAttr
  // value.
  if (sugarIsa<PointerAttr>(ptrValue))
    return UninitMemAttr::get(resultType);

  // If the operand is an immediate store_to_mem, just return the value.
  if (auto storeToMem = sugarDynCast<StoreToMemAttr>(ptrValue))
    return storeToMem.getValue();

  return {};
}

static TypedAttr simplifyVariadicPtrMap(TypedAttr variadicOperand,
                                        TypedAttr addrSpaceOperand,
                                        Type resultType) {
  // Fold a concrete variadic list of types.
  auto variadic = sugarDynCast<ParamListAttr>(variadicOperand);
  if (!variadic)
    return {};

  auto resultEltType = cast<ParamListType>(resultType).getElementType();

  SmallVector<TypedAttr> results;
  // Map each type to PointerType of their type, retaining their metatype.
  for (auto elt : variadic.getValues()) {
    Type typeValue =
        PointerType::get(TypeValueType::get(elt), addrSpaceOperand);
    Type mlirType = PointerType::get(ParamType::get(elt), addrSpaceOperand);
    results.push_back(TypeParamAttr::get(typeValue, mlirType, resultEltType));
  }

  return ParamListAttr::get(results, cast<ParamListType>(resultType));
}

static TypedAttr simplifyVariadicPtrRemoveMap(TypedAttr variadicOperand,
                                              Type resultType) {
  // Fold a concrete variadic list of types.
  auto variadic = sugarDynCast<ParamListAttr>(variadicOperand);
  if (!variadic)
    return {};

  auto resultEltType = cast<ParamListType>(resultType).getElementType();

  SmallVector<TypedAttr> results;
  // Map each type from a PointerType of the element type.
  for (auto elt : variadic.getValues()) {
    auto eltCst = sugarDynCast<TypeParamAttr>(elt);
    if (!eltCst || !isa<PointerType>(eltCst.getMlirType()))
      return {};

    results.push_back(TypeParamAttr::get(
        cast<PointerType>(eltCst.getTypeValue()).getElementType(),
        cast<PointerType>(eltCst.getMlirType()).getElementType(),
        resultEltType));
  }
  return ParamListAttr::get(results, cast<ParamListType>(resultType));
}

static TypedAttr simplifyStrConcat(TypedAttr lhs, TypedAttr rhs) {
  auto lhsS = sugarDynCast<StringAttr>(lhs);
  if (!lhsS)
    return {};

  auto rhsS = sugarDynCast<StringAttr>(rhs);
  if (!rhsS)
    return {};
  SmallString<80> buffer;
  buffer.reserve(lhsS.size() + rhsS.size());
  buffer.append(lhsS.strref());
  buffer.append(rhsS.strref());
  return StringAttr::get(buffer, lhs.getType());
}

static TypedAttr simplifyFunctionGetArgTypes(MLIRContext *ctx,
                                             TypedAttr operand,
                                             Type resultType) {
  assert(resultType && "function_get_arg_types requires a result type");

  if (!::isa<ParamListType>(resultType))
    return {};
  auto variadicType = sugarDynCast<ParamListType>(resultType);
  auto traitType = variadicType.getElementType();

  Type mlirType;

  if (auto paramRef1 = sugarDynCast<ParamDeclRefAttr>(operand))
    return {};

  else if (auto typeConstAttr = sugarDynCast<TypeParamAttr>(operand)) {
    mlirType = typeConstAttr.getMlirType();
  } else if (auto paramIndexRef = sugarDynCast<ParamIndexRefAttr>(operand)) {
    mlirType = paramIndexRef.getType();
  } else if (auto symbol = FuncSymbolGenerator::dynCast(operand)) {
    mlirType = symbol.getType();
  } else {
    return {};
  }

  ArrayRef<Type> argTypes;
  if (auto sigGen = sugarDynCast<FuncTypeGeneratorType>(mlirType))
    argTypes = sigGen.getBody().getArguments();
  else
    return {};

  SmallVector<TypedAttr> results;
  // TODO(MOCO-1106): Add a vtable here, see
  // https://www.notion.so/modularai/1571044d37bb80198d96f6772ebb1515
  for (Type type : argTypes)
    results.push_back(TypeParamAttr::get(type, traitType));
  return ParamListAttr::get(results, variadicType);
}

constexpr POC migratedPOCs[] = {
    POC::Add,       POC::Mul,  POC::MulNoWrap, POC::And,      POC::Or,
    POC::Xor,       POC::Max,  POC::Min,       POC::Shl,      POC::Shr,
    POC::Div,       POC::DivS, POC::DivU,      POC::CeilDivS, POC::CeilDivU,
    POC::FloorDivS, POC::RemS, POC::RemU,      POC::Mod,      POC::EQ,
    POC::LT,        POC::LE};

TypedAttr KGEN::foldBoolConjunction(ArrayRef<TypedAttr> conjuncts) {
  assert(!conjuncts.empty() && "conjunction has no conjuncts");
  MLIRContext *ctx = conjuncts.front().getContext();

  // A scalar-bool AND only exists in folded form, so conjoining onto an
  // assumption set only costs the new clauses' inserts, not a refold of the
  // whole set.
  // TODO: Seed from the largest scalar-bool AND once the fold is
  // order-independent. Today `conforms_to` slots on one type value that jointly
  // prove a packed bound keep whichever form was inserted first.
  SmallVector<TypedAttr> clauses;
  auto seed = dyn_cast<ParamOperatorAttr>(getCanonicalAttr(conjuncts.front()));
  if (seed && seed.getOpcode() == POC::And &&
      isScalarOf<KGENDType::kBool>(seed.getType())) {
    llvm::append_range(clauses, seed.getOperands());
    conjuncts = conjuncts.drop_front();
  }
  for (TypedAttr conjunct : conjuncts) {
    if (insertClause(clauses, getCanonicalAttr(conjunct)) ==
        ClauseInsertResult::Contradiction)
      return SIMDAttr::getScalarBool(ctx, false);
  }
  if (clauses.empty())
    return SIMDAttr::getScalarBool(ctx, true);
  if (clauses.size() == 1)
    return clauses[0];
  llvm::stable_sort(clauses, ParameterAttr::compare);
  // `Base::get`, not `get`: the latter folds through `simplifyAnd`, which
  // calls back here on the same clauses.
  return ParamOperatorAttr::Base::get(ctx, POC::And, clauses,
                                      SIMDType::getScalarBoolType(ctx));
}

/// Construct a arithmetic parameter operator attribute, folding it (in the form
/// of SIMD) if possible. Return nullptr if the opcode is not an arithmetic
/// POC.
static TypedAttr getArithParamOperator(MLIRContext *ctx, POC opcode,
                                       ArrayRef<TypedAttr> operandsIn,
                                       Type origResultType) {
  if (!llvm::is_contained(migratedPOCs, opcode))
    return {};

  bool needSIMDConv =
      getEquivalentSIMDType(operandsIn.front().getType()) != nullptr;

  if (llvm::is_contained({POC::LE, POC::LT, POC::EQ}, opcode)) {
    origResultType = [&]() -> Type {
      // LT, LE and EQ are all boolean expressions.
      auto boolDType = DTypeConstantAttr::get(ctx, KGENDType::kBool);

      // Inherit the simd_size for lane-wise comparisons.
      if (auto simdType = dyn_cast<SIMDType>(origResultType))
        return SIMDType::get(simdType.getSize(), boolDType);

      return SIMDType::get(1, boolDType);
    }();
  }

  // We turn `(poc x, y)` into
  // cast_to_builtin(
  //   poc cast_from_builtin(x), cast_from_builtin(y)
  // )
  // s.t. all the folding are performed on SIMD types.
  //
  // TODO: the canonicalization process can be removed upon the Int/SIMD
  // unification
  SmallVector<TypedAttr, 4> operands =
      llvm::map_to_vector(operandsIn, [&](TypedAttr operand) -> TypedAttr {
        if (!needSIMDConv)
          return operand;
        return CastFromBuiltinAttr::get(operand);
      });

  SIMDType resultSIMDType = getEquivalentSIMDType(origResultType);
  if (!resultSIMDType)
    resultSIMDType = cast<SIMDType>(origResultType);

  Attribute result;
  if (resultSIMDType.getResolvedDType() && resultSIMDType.getResolvedSize()) {
    // Fold only if the simd type is not parametric.
    switch (opcode) {
    case POC::Add:
      result = simplifyAdd(operands);
      break;
    case POC::MulNoWrap:
      [[fallthrough]];
    case POC::Mul:
      result = simplifyGenericMul(operands, opcode);
      break;
    case POC::And:
      result = simplifyAnd(operands, resultSIMDType);
      break;
    case POC::Or:
      result = simplifyOr(operands);
      break;
    case POC::Xor:
      result = simplifyXor(operands);
      break;
    case POC::Max:
      result = simplifyMax(operands);
      break;
    case POC::Min:
      result = simplifyMin(operands);
      break;
    case POC::Shl:
      result = simplifyShl(operands);
      break;
    case POC::Shr:
      result = simplifyShr(operands);
      break;
    case POC::Div:
      result = simplifyDiv(operands);
      break;
    case POC::DivS:
      result = simplifyDiv(operands);
      break;
    case POC::DivU:
      result = simplifyDiv(operands);
      break;
    case POC::CeilDivS:
      result = simplifyCeilDiv(operands);
      break;
    case POC::CeilDivU:
      result = simplifyCeilDiv(operands);
      break;
    case POC::FloorDivS:
      result = simplifyFloorDiv(operands);
      break;
    case POC::RemS:
      result = simplifyMod(operands);
      break;
    case POC::RemU:
      result = simplifyMod(operands);
      break;
    case POC::Mod:
      result = simplifyMod(operands);
      break;
    case POC::LT:
    case POC::LE:
      result = simplifyRelationalCompare(opcode, operands);
      break;
    // TODO: Fold all POCs above in SIMD forms.
    case POC::EQ:
      result = simplifyEQ(operands);
      break;
    default:
      llvm_unreachable("unhandled opcode");
    }
  }

  // Delete after builtin/SIMD unification.
  TypedAttr ret = result ? cast<TypedAttr>(result)
                         : ParamOperatorAttr::Base::get(ctx, opcode, operands,
                                                        resultSIMDType);

  // Cast back to the original type if needed.
  if (ret.getType() != origResultType)
    ret = CastToBuiltinAttr::get(ctx, ret, origResultType);

  return ret;
}

/// Construct a parameter operator attribute, folding it if possible.
static TypedAttr getParamOperator(MLIRContext *ctx, POC opcode,
                                  ArrayRef<TypedAttr> operandsIn,
                                  Type resultType) {
  // Fold arithmetic POCs in SIMD forms.
  if (auto ret = getArithParamOperator(ctx, opcode, operandsIn, resultType))
    return ret;

  SmallVector<TypedAttr, 4> operands(operandsIn.begin(), operandsIn.end());

  // Verify and canonicalize parameter expressions.
  Attribute result;
  switch (opcode) {
  case POC::Cond:
    result = simplifyCond(operands);
    break;
  // For Cond, we probably just want to change the condition operand to
  // scalar<bool> after fully migrated.
  case POC::CurrentTarget:
    resultType = TargetType::get(ctx);
    break;
  case POC::TargetHasFeature:
    result = simplifyHasFeature(operands);
    resultType = IntegerType::get(ctx, 1);
    break;
  case POC::TargetGetField:
    result = simplifyTargetGetField(operands, resultType);
    break;
  case POC::CrossCompilation:
    resultType = IntegerType::get(ctx, 1);
    break;
  case POC::AcceleratorArch:
    resultType = StringType::get(ctx);
    break;
  case POC::DataToStr:
    simplifyDataToStr(operands);
    resultType = StringType::get(ctx);
    break;
  case POC::StringAddress: // Can't simplify.
    break;
  case POC::StrConcat:
    result = simplifyStrConcat(operands[0], operands[1]);
    resultType = StringType::get(ctx);
    break;
  case POC::FunctionGetArgTypes:
    result = simplifyFunctionGetArgTypes(ctx, operands[0], resultType);
    break;
  case POC::GetSizeOf:
    result = simplifyGetSizeOf(operands, resultType);
    break;
  case POC::GetAlignOf:
    result = simplifyGetAlignOf(operands, resultType);
    break;
  case POC::Apply:
    result = simplifyApply(operands, resultType);
    break;
  case POC::Rebind:
    result = simplifyRebind(operands, resultType);
    break;
  case POC::ApplyResultSlot:
  case POC::GetEnv:
  case POC::AttrToStr:
    result = {};
    break;
  case POC::PtrBitcast:
    result = simplifyPtrBitcast(operands, resultType);
    break;
  case POC::LoadFromMem:
    result = simplifyLoadFromMem(operands, resultType);
    break;
  case POC::VariadicPtrMap:
    assert(operands.size() == 2 && "variadic_ptr_map always has 2 operands");
    result = simplifyVariadicPtrMap(operands[0], operands[1], resultType);
    break;
  case POC::VariadicPtrRemoveMap:
    assert(operands.size() == 1 && "variadic_ptrremove_map has 1 operand");
    result = simplifyVariadicPtrRemoveMap(operands[0], resultType);
    break;
  default:
    llvm_unreachable("unhandled opcode");
  }

  // If we folded to an operand, return it.
  if (result)
    return cast<TypedAttr>(result);

  return ParamOperatorAttr::Base::get(ctx, opcode, operands, resultType);
}

TypedAttr ParamOperatorAttr::get(MLIRContext *context, POC opcode,
                                 ArrayRef<TypedAttr> operandsIn, Type type) {
  return getParamOperator(context, opcode, operandsIn, type);
}

TypedAttr
ParamOperatorAttr::getChecked(function_ref<InFlightDiagnostic()> emitError,
                              MLIRContext *context, POC opcode,
                              ArrayRef<TypedAttr> operandsIn, Type type) {
  if (failed(verify(emitError, opcode, operandsIn, type)))
    return {};
  return get(context, opcode, operandsIn, type);
}

ErrorOr<Type> inferParamOperatorResultType(POC opcode,
                                           ArrayRef<TypedAttr> operandsIn) {
  // All operands must have the same type.  The result type is usually the
  // same as the operands, but is i1 for comparisons (overridden below).
  Type resultType;
  if (opcode == POC::Cond)
    resultType = operandsIn[1].getType();
  else if (opcode == POC::GetSizeOf || opcode == POC::GetAlignOf)
    resultType = SIMDType::getScalarIndexType(operandsIn.front().getContext());
  else
    resultType = operandsIn.front().getType();
  // Raise error if operands do not have the same type for certain POCs.
  if (!llvm::is_contained({POC::Apply, POC::ApplyResultSlot, POC::DataToStr,
                           POC::TargetHasFeature, POC::TargetGetField,
                           POC::AcceleratorArch, POC::GetSizeOf,
                           POC::GetAlignOf, POC::GetEnv, POC::VariadicPtrMap,
                           POC::VariadicPtrRemoveMap, POC::StringAddress},
                          opcode) &&
      !llvm::all_of(operandsIn.drop_front(), [&](auto op) {
        return isEqualCanon(op.getType(), resultType);
      })) {
    return Error(llvm::formatv(
        "POC opcode {}: Operands must have same type, got [{}]", opcode,
        llvm::join(llvm::map_range(operandsIn,
                                   [](TypedAttr attr) {
                                     return llvm::formatv("{}", attr);
                                   }),
                   ", ")));
  }
  return resultType;
}

TypedAttr
ParamOperatorAttr::getChecked(function_ref<InFlightDiagnostic()> emitError,
                              POC opcode, ArrayRef<TypedAttr> operandsIn) {
  auto resultTypeOr = inferParamOperatorResultType(opcode, operandsIn);
  if (failed(resultTypeOr)) {
    emitError() << resultTypeOr.takeError();
    return {};
  }
  if (failed(verify(emitError, opcode, operandsIn, *resultTypeOr)))
    return {};
  return get(opcode, operandsIn);
}

TypedAttr ParamOperatorAttr::get(POC opcode, ArrayRef<TypedAttr> operandsIn) {
  assert(!operandsIn.empty() && "Cannot have expr with no operands");
  auto resultTypeOr = inferParamOperatorResultType(opcode, operandsIn);
  assert(succeeded(resultTypeOr) && "failed to infer result type");
  return getParamOperator(operandsIn.front().getContext(), opcode, operandsIn,
                          *resultTypeOr);
}

/// Return (not x) which is the same as (xor x, true).  The `operand` value
/// must have type `i1`/`scalar<bool>`.
TypedAttr ParamOperatorAttr::getNot(TypedAttr operand) {
  TypedAttr one = BoolAttr::get(operand.getContext(), true);
  if (auto simdType = dyn_cast<SIMDType>(operand.getType())) {
    one = splatBuiltinToSIMD(one, simdType.getSize());
    assert(one.getType() == simdType);
  }
  return ParamOperatorAttr::get(POC::Xor, {operand, one});
}

/// Return (neg x) which is the same as (mul x, -1).  The `operand` value
/// must have `index` type.
TypedAttr ParamOperatorAttr::getNeg(TypedAttr operand) {
  TypedAttr minusOne = [&]() -> TypedAttr {
    if (auto simdType = dyn_cast<SIMDType>(operand.getType()))
      return splatIntLiteralToSIMD(-1, simdType);
    return IntegerAttr::get(operand.getType(), -1);
  }();
  return ParamOperatorAttr::get(POC::Mul, operand, minusOne);
}

/// Return (x-y) which is the same as (add x, (neg y)).  The `operand` value
/// must have `index` type.
TypedAttr ParamOperatorAttr::getSub(TypedAttr lhs, TypedAttr rhs) {
  return get(POC::Add, lhs, getNeg(rhs));
}

/// If the specified attribute is a rebind, return its operand, otherwise
/// return the rebind itself.
TypedAttr ParamOperatorAttr::stripRebind(TypedAttr src) {
  if (auto rebind = dyn_castPE(POC::Rebind, src))
    return rebind.getOperand(0);
  return src;
}

/// Parameter operators are the basis of parameter expressions and are never
/// simple constants.
bool ParamOperatorAttr::isConstant() const { return false; }

/// Sort operators by opcode, then number of operands, then recursively sort by
/// operand values.
bool ParamOperatorAttr::isLessThan(Attribute rhs) const {
  auto op = ::cast<ParamOperatorAttr>(rhs);

  // Sort by string value of the opcode.
  if (getOpcode() != op.getOpcode())
    return stringifyPOC(getOpcode()) < stringifyPOC(op.getOpcode());

  // If they are the same opcode, sort by arity. More complex expressions are to
  // the left.
  if (getNumOperands() != op.getNumOperands())
    return getNumOperands() > op.getNumOperands();

  // We know the two subexpressions are different (they'd otherwise be pointer
  // equivalent) so just go compare all of the elements.
  for (auto [lhs, rhs] : llvm::zip(getOperands(), op.getOperands())) {
    if (ParameterAttr::compare(lhs, rhs))
      return true;
    if (ParameterAttr::compare(rhs, lhs))
      return false;
  }

  return false;
}

//===----------------------------------------------------------------------===//
// ParamIdenticalAttr
//===----------------------------------------------------------------------===//

/// Decide whether two parameter values denote the same value, relying on MLIR's
/// canonicalization of attributes to do most of the job for us. Returns nullopt
/// if the question cannot be settled here.
static std::optional<bool> decideParamIdentical(IdentityOperand &lhs,
                                                IdentityOperand &rhs) {
  // An unknown stands in for a value nobody knows, so neither fold below may
  // conclude the two are the *same* value -- not even the same representation
  // twice. Concluding they *differ* stays sound wherever the reason does not
  // run through the unknown, which is why the struct nominality rules below are
  // unguarded; the value comparison declines on its own.
  //
  // Detecting an unknown means walking the tree, so only ask once a fold is
  // otherwise about to fire.

  // Folding to True is easy: if the values have pointer equality, they are the
  // same value.
  if (lhs.getCanonical() == rhs.getCanonical()) {
    // One side answers for both here -- it is the same attribute.
    if (lhs.hasUnknown())
      return std::nullopt;
    return true;
  }

  Type lhsTypeVal = lhs.getTypeValue();
  Type rhsTypeVal = rhs.getTypeValue();
  if (lhsTypeVal && rhsTypeVal &&
      (lhsTypeVal == rhsTypeVal ||
       lhs.getCanonicalTypeValue() == rhs.getCanonicalTypeValue())) {
    if (lhs.hasUnknown() || rhs.hasUnknown())
      return std::nullopt;
    return true;
  }

  // We support upcast on param list too, look through those: as long as each
  // element of a parameter list is the same, the list is identical. We need to
  // peel off the list here since the upcast will be sunk into the constant
  // param list during canonicalization.
  auto lList = dyn_cast<ParamListAttr>(lhs.getCanonical());
  auto rList = dyn_cast<ParamListAttr>(rhs.getCanonical());
  if (lList && rList && lList.getValues().size() == rList.getValues().size()) {
    bool allSame = true;
    for (auto [l, r] : llvm::zip_equal(lList.getValues(), rList.getValues())) {
      IdentityOperand lhsOperand(l), rhsOperand(r);
      std::optional<bool> same = decideParamIdentical(lhsOperand, rhsOperand);
      if (same && !*same)
        return false;
      allSame &= same.value_or(false);
    }
    if (allSame)
      return true;
    return std::nullopt;
  }

  // Folding to False is a lot harder:
  // If either side contains expression nodes that still need to be evaluated,
  // we cannot fold to False since after evaluation they may become equal.
  // Conservatively we only fold if both sides are simple constants (fully
  // evaluated & contains no parameter references).
  if (lhs.isSimpleConstant() && rhs.isSimpleConstant()) {
    // Two distinct fully-evaluated values are different values -- unless the
    // difference is confined to index-like leaves, whose numbers depend on the
    // index bit width. Those defer to `evaluateWithContext` below.
    return areSimpleConstantsEqual(lhs.getValue(), rhs.getValue());
  }

  // Type inequality is a bit stronger due to nominality of struct types.
  // If both sides are type values and they point to different type references,
  // we can fold to False.
  if (lhs.isTypeParam() && rhs.isTypeParam()) {
    SymbolRefAttr lhsStructRef = lhs.getStructRef();
    SymbolRefAttr rhsStructRef = rhs.getStructRef();
    if (lhsStructRef && rhsStructRef) {
      // Both sides are struct types. If the referenced symbols are different,
      // they are never the same value.
      if (lhsStructRef != rhsStructRef)
        return false;
    } else if (static_cast<bool>(lhsStructRef) !=
               static_cast<bool>(rhsStructRef)) {
      // One side is a struct type and the other is not, so they are never the
      // same value -- but only decide that once the non-struct side is fully
      // evaluated, since otherwise it might still evaluate to a struct.
      if (lhsStructRef && rhs.isSimpleConstant())
        return false;
      if (rhsStructRef && lhs.isSimpleConstant())
        return false;
    }
  }

  // Otherwise can't decide something like `identical(x, y)`.
  return std::nullopt;
}

/// Decide whether all of `operands` are identical (nullopt if undecided).
///
/// Identity is transitive, so an operand proven identical to an earlier one
/// says nothing further and is dropped; `representatives` receives the ones
/// that survive, in the order given. Pass `operands` already sorted for the
/// residual to come back in canonical order. Returns nullopt when that residual
/// is the answer.
static std::optional<bool>
decideIdenticalOperands(ArrayRef<TypedAttr> operands,
                        SmallVectorImpl<TypedAttr> &representatives) {
  representatives.clear();

  // Quadratic in the operand count, which is bounded by what a source-level
  // identity chain can spell. Scanning every representative rather than
  // stopping at the first match is what lets a later operand surface a
  // contradiction between two that could not be compared directly.
  SmallVector<IdentityOperand> prepared;
  for (TypedAttr operand : operands) {
    IdentityOperand candidate(operand);
    bool proven = false;
    for (IdentityOperand &representative : prepared) {
      std::optional<bool> same =
          decideParamIdentical(representative, candidate);
      if (!same)
        continue;
      // One pair that cannot denote the same value settles the whole set.
      if (!*same)
        return false;
      proven = true;
    }
    if (!proven) {
      prepared.push_back(std::move(candidate));
      representatives.push_back(operand);
    }
  }

  // A single value is the same value as itself, with no pair left to disagree.
  if (representatives.size() <= 1)
    return true;
  return std::nullopt;
}

Type ParamIdenticalAttr::getType() const {
  return SIMDType::getScalarBoolType(getContext());
}

TypedAttr ParamIdenticalAttr::get(ArrayRef<TypedAttr> operandsIn) {
  // The context comes from an operand, and `Base::get` only runs the verifier
  // under assertions, so hold that much here too.
  assert(!operandsIn.empty() && "identity needs an operand for its context");
  MLIRContext *ctx = operandsIn.front().getContext();

  // Identity wrappers do not change which value an operand denotes, so members
  // are compared bare. Sorting is what uniques `identical(t2, t1)` with
  // `identical(t1, t2)`, and it makes the merge below independent of the order
  // given. Equal attributes are not deduplicated here: two `?` need not be the
  // same value, so only `decideIdenticalOperands` may merge members.
  SmallVector<TypedAttr> operands;
  operands.reserve(operandsIn.size());
  for (TypedAttr operand : operandsIn)
    operands.push_back(stripIdentityWrappers(operand));
  llvm::stable_sort(operands, ParameterAttr::compare);

  SmallVector<TypedAttr> representatives;
  if (std::optional<bool> decided =
          decideIdenticalOperands(operands, representatives))
    return SIMDAttr::getScalarBool(ctx, *decided);

  // Bare members of mixed metatypes are rebound to one type to satisfy the
  // verifier.
  Type reprType = representatives.front().getType();
  for (TypedAttr &member : representatives)
    member = ParamOperatorAttr::getRebind(member, reprType);
  return Base::get(ctx, representatives);
}

TypedAttr ParamIdenticalAttr::get(MLIRContext *ctx,
                                  ArrayRef<TypedAttr> operands) {
  return get(operands);
}

TypedAttr
ParamIdenticalAttr::getChecked(function_ref<InFlightDiagnostic()> emitError,
                               ArrayRef<TypedAttr> operands) {
  if (failed(verify(emitError, operands)))
    return {};
  return get(operands);
}

TypedAttr
ParamIdenticalAttr::getChecked(function_ref<InFlightDiagnostic()> emitError,
                               MLIRContext *ctx, ArrayRef<TypedAttr> operands) {
  if (failed(verify(emitError, operands)))
    return {};
  return get(operands);
}

TypedAttr ParamIdenticalAttr::get(TypedAttr lhs, TypedAttr rhs) {
  return get({lhs, rhs});
}

TypedAttr
ParamIdenticalAttr::getChecked(function_ref<InFlightDiagnostic()> emitError,
                               TypedAttr lhs, TypedAttr rhs) {
  return getChecked(emitError, {lhs, rhs});
}

LogicalResult
ParamIdenticalAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                           ArrayRef<TypedAttr> operands) {
  if (operands.size() < 2)
    return emitError() << "'param.identical' must have at least two operands";

  if (!llvm::all_of(operands.drop_front(), [&](TypedAttr operand) {
        return operand.getType() == operands.front().getType();
      }))
    return emitError() << "operand type mismatch";

  return success();
}

bool ParamIdenticalAttr::isConstant() const { return false; }

//===----------------------------------------------------------------------===//
// PropositionChainAttr
//===----------------------------------------------------------------------===//

/// Rewrite a canonical proposition into value-level `and`/`or` operators,
/// recursing through chains and negation.
static TypedAttr toLogicalForm(TypedAttr prop) {
  if (auto chain = dyn_cast<PropositionChainAttr>(prop)) {
    auto opcode =
        chain.getKind() == PropositionChainKind::And ? POC::And : POC::Or;
    return ParamOperatorAttr::get(
        opcode, llvm::map_to_vector(chain.getOperands(), toLogicalForm));
  }
  if (auto op = dyn_cast<ParamOperatorAttr>(prop);
      op && op.getOpcode() == POC::Xor)
    return ParamOperatorAttr::get(
        POC::Xor, llvm::map_to_vector(op.getOperands(), toLogicalForm));
  return prop;
}

TypedAttr PropositionChainAttr::getLogicalForm(TypedAttr prop) {
  return toLogicalForm(getCanonicalAttr(prop));
}

Type PropositionChainAttr::getType() const {
  return SIMDType::getScalarBoolType(getContext());
}

bool PropositionChainAttr::isDecidingConstant(PropositionChainKind kind,
                                              TypedAttr operand) {
  auto constant = sugarDynCast<SIMDAttr>(operand);
  if (!constant)
    return false;
  return kind == PropositionChainKind::And ? isAllIntLikeZero(constant)
                                           : isAllIntLikeOne(constant);
}

TypedAttr PropositionChainAttr::get(PropositionChainKind kind,
                                    ArrayRef<TypedAttr> operandsIn) {
  assert(!operandsIn.empty() && "a chain needs an operand for its context");
  MLIRContext *ctx = operandsIn.front().getContext();

  // Never reorder: a later operand may assume the earlier ones. A nested chain
  // is already in fold form, so it holds no constant and one level of
  // flattening suffices. Sugar must not block flattening.
  SmallVector<TypedAttr> operands;
  for (TypedAttr operand : operandsIn) {
    if (isDecidingConstant(kind, operand))
      return operand;
    if (sugarIsa<SIMDAttr>(operand))
      continue;
    auto nested = sugarDynCast<PropositionChainAttr>(operand);
    ArrayRef<TypedAttr> parts = nested && nested.getKind() == kind
                                    ? nested.getOperands()
                                    : ArrayRef<TypedAttr>(operand);
    for (TypedAttr part : parts)
      if (!llvm::is_contained(operands, part))
        operands.push_back(part);
  }

  if (operands.empty())
    return SIMDAttr::getScalarBool(ctx, kind == PropositionChainKind::And);
  if (operands.size() == 1)
    return operands.front();
  return Base::get(ctx, kind, operands);
}

TypedAttr PropositionChainAttr::get(MLIRContext *ctx, PropositionChainKind kind,
                                    ArrayRef<TypedAttr> operands) {
  return get(kind, operands);
}

TypedAttr
PropositionChainAttr::getChecked(function_ref<InFlightDiagnostic()> emitError,
                                 PropositionChainKind kind,
                                 ArrayRef<TypedAttr> operands) {
  if (failed(verify(emitError, kind, operands)))
    return {};
  return get(kind, operands);
}

TypedAttr
PropositionChainAttr::getChecked(function_ref<InFlightDiagnostic()> emitError,
                                 MLIRContext *ctx, PropositionChainKind kind,
                                 ArrayRef<TypedAttr> operands) {
  if (failed(verify(emitError, kind, operands)))
    return {};
  return get(kind, operands);
}

LogicalResult
PropositionChainAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                             PropositionChainKind kind,
                             ArrayRef<TypedAttr> operands) {
  if (operands.size() < 2)
    return emitError() << "'prop_chain' must have at least two operands";

  if (!llvm::all_of(operands, [](TypedAttr operand) {
        return isScalarOf<KGENDType::kBool>(operand.getType());
      }))
    return emitError() << "'prop_chain' operands must be '!kgen.scalar<bool>'";

  return success();
}

bool PropositionChainAttr::isConstant() const { return false; }

bool PropositionChainAttr::isLessThan(Attribute rhs) const {
  auto other = ::cast<PropositionChainAttr>(rhs);
  if (getKind() != other.getKind())
    return getKind() < other.getKind();
  return ParameterAttr::compareSubElements(*this, rhs);
}

LogicalResult
PropositionChainAttr::printDisplayValue(AsmPrinter &p,
                                        KGENParamPrinter &printer) const {
  p << "#kgen.prop_chain<" << stringifyEnum(getKind()) << ", [";
  llvm::interleaveComma(getOperands(), p, [&](TypedAttr operand) {
    printer.printParamValue(p, operand);
  });
  p << "]>";
  return success();
}

//===----------------------------------------------------------------------===//
// MLIROpAttr
//===----------------------------------------------------------------------===//

LogicalResult MLIROpAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                                 StringAttr name, DictionaryAttr attrs,
                                 FuncTypeGeneratorType type) {
  if (type.getBody().getNumResults() != 1)
    return emitError()
           << "operation parameter expression must return one result";
  if (!type.isFullyBound())
    return emitError()
           << "operation parameter expression must be a concrete signature";
  return success();
}

/// An MLIR operation attribute is always a constant.
bool MLIROpAttr::isConstant() const { return true; }

TypedAttr KGEN::emitMLIROperationCall(
    StringRef opName,
    ArrayRef<std::pair<StringAttr (*)(mlir::OperationName), Attribute>> attrs,
    ArrayRef<TypedAttr> operands, Type resultType) {
  MLIRContext *ctx = resultType.getContext();
  mlir::OperationName name(opName, ctx);
  NamedAttrList attrList;
  for (auto [attrName, value] : attrs)
    attrList.append(attrName(name), value);
  SmallVector<Type> operandTypes;
  for (TypedAttr operand : operands)
    operandTypes.push_back(operand.getType());
  SmallVector<TypedAttr> applyOperands;
  applyOperands.push_back(
      MLIROpAttr::get(name.getIdentifier(), attrList.getDictionary(ctx),
                      FuncTypeGeneratorType::get(
                          /*inputParamTypes=*/{},
                          FunctionType::get(ctx, operandTypes, resultType))));
  llvm::append_range(applyOperands, operands);
  return ParamOperatorAttr::get(POC::Apply, applyOperands);
}

//===----------------------------------------------------------------------===//
// ClosureRefAttr
//===----------------------------------------------------------------------===//

static ParseResult parseClosureSymbolValue(
    AsmParser &p, SymbolRefAttr &symbol, StringAttr &nestedFunctionName,
    ClosureMethodAttr &method, SmallVector<TypedAttr> &paramValues) {
  if (p.parseAttribute(symbol) || p.parseComma() ||
      p.parseAttribute(nestedFunctionName) || p.parseComma() ||
      p.parseAttribute(method))
    return failure();
  if (succeeded(p.parseOptionalComma())) {
    if (parseParameterValues(p, paramValues))
      return failure();
  }
  return success();
}

static void printClosureSymbolValue(AsmPrinter &p, SymbolRefAttr symbol,
                                    StringAttr nestedFunctionName,
                                    ClosureMethodAttr method,
                                    ArrayRef<TypedAttr> paramValues) {
  p << symbol << ", " << nestedFunctionName << ", " << method;
  if (!paramValues.empty()) {
    p << ", ";
    printParameterValues(p, paramValues);
  }
}

//===----------------------------------------------------------------------===//
// DeferredAttr
//===----------------------------------------------------------------------===//

Type DeferredAttr::getType() const {
  return KGEN::DeferredType::get(getContext());
}

LogicalResult
DeferredAttr::verify(llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
                     Attribute attr) {
  if (::isa<TypedAttr>(attr))
    return emitError()
           << "`#kgen.deferred` can only be used for non-typed attributes";
  return success();
}

//===----------------------------------------------------------------------===//
// AttrCtorDeferredAttr
//===----------------------------------------------------------------------===//

Type AttrCtorDeferredAttr::getType() const {
  return KGEN::DeferredType::get(getContext());
}

LogicalResult AttrCtorDeferredAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
    ArrayRef<TypedAttr> strings) {

  for (TypedAttr attr : strings) {
    if (!::isa<StringAttr, ToStringDeferredAttr>(attr))
      return emitError()
             << "`#kgen.attr_ctor_deferred` can only be used for 'StringAttr', "
                "or '#kgen.to_string_deferred', but got '"
             << attr << '\'';
  }
  return success();
}

//===----------------------------------------------------------------------===//
// ToStringDeferredAttr
//===----------------------------------------------------------------------===//

Type ToStringDeferredAttr::getType() const {
  return StringAttr::get(getContext()).getType();
}

//===----------------------------------------------------------------------===//
// ConstraintAttr
//===----------------------------------------------------------------------===//

LogicalResult
ConstraintAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                       TypedAttr proposition, LocationAttr loc,
                       StringAttr message) {
  // Verify that the proposition has i1 type
  if (auto t = dyn_cast<SIMDType>(proposition.getType());
      !t || !t.getResolvedDType() || !t.getResolvedDType()->isBool()) {
    return emitError()
           << "constraint proposition must have scalar<bool> type, but got "
           << proposition.getType();
  }
  return success();
}

ConstraintAttr
ConstraintAttr::getChecked(function_ref<InFlightDiagnostic()> emitError,
                           TypedAttr proposition, LocationAttr loc,
                           StringAttr message) {
  if (failed(verify(emitError, proposition, loc, message)))
    return {};
  return get(proposition, loc, message);
}

ConstraintAttr ConstraintAttr::get(TypedAttr proposition, LocationAttr loc,
                                   StringAttr message) {
  return get(proposition.getContext(), proposition, loc, message);
}

//===----------------------------------------------------------------------===//
// CastFromBuiltinAttr / CastToBuiltinAttr
//===----------------------------------------------------------------------===//

static bool shouldSinkCast(POC opcode, ArrayRef<TypedAttr> operandsIn) {
  if (!llvm::is_contained(migratedPOCs, opcode))
    return false;

  // We know all migrated POC have operands of the same type.
  Type operandType = operandsIn.front().getType();

  // FIXME: this is because EQ/IN can be used to test type equality, yet we
  // can not have a simd of type values.
  return getEquivalentSIMDType(operandType) != nullptr;
}

TypedAttr CastFromBuiltinAttr::get(MLIRContext *ctx, TypedAttr arg,
                                   SIMDType out_type) {
  if (auto fold = KGEN::foldCastFromBuiltin(arg, out_type)) {
    auto ret = cast<TypedAttr>(cast<Attribute>(fold));
    // Retain sugar if the arg pre-folded is a sugar.
    if (auto argSugar = dyn_cast<SugarAttr>(arg)) {
      ret = SugarAttr::getPreserved(
          Base::get(ctx, argSugar.getSugared(), out_type), ret);
    }
    return ret;
  }

  // Else, try sink the cast_from_builtin to the leaf of the expression,
  // s.t.,
  // cast_from_builtin(i * j) -> cast_from_builtin(i) * cast_from_builtin(j)
  if (auto expr = dyn_cast<ParamOperatorAttr>(arg)) {
    if (shouldSinkCast(expr.getOpcode(), expr.getOperands())) {
      auto operands =
          llvm::map_to_vector(expr.getOperands(), [&](auto operand) {
            return splatBuiltinToSIMD(operand, out_type.getSize());
          });
      return ParamOperatorAttr::get(expr.getOpcode(), operands);
    } else if (expr.getOpcode() == POC::Cond) {
      // POC::Cond is not a lane-wise select, keep the original cond operand,
      // sink the cast on the expressions to be selected.
      return ParamOperatorAttr::get(
          POC::Cond, {
                         expr.getOperand(0),
                         CastFromBuiltinAttr::get(expr.getOperand(1)),
                         CastFromBuiltinAttr::get(expr.getOperand(2)),
                     });
    }
  }
  return Base::get(ctx, arg, out_type);
}

TypedAttr
CastFromBuiltinAttr::getChecked(function_ref<InFlightDiagnostic()> emitError,
                                MLIRContext *context, TypedAttr value,
                                SIMDType out_type) {
  if (failed(verify(emitError, value, out_type)))
    return {};
  return CastFromBuiltinAttr::get(context, value, out_type);
}

SIMDType CastFromBuiltinAttr::getInferredResultType(TypedAttr arg) {
  return getEquivalentSIMDType(arg.getType());
}

TypedAttr CastFromBuiltinAttr::get(TypedAttr arg) {
  SIMDType simdType = getInferredResultType(arg);
  if (!simdType)
    return {};
  return get(arg.getContext(), arg, simdType);
}

TypedAttr
CastFromBuiltinAttr::getChecked(function_ref<InFlightDiagnostic()> emitError,
                                TypedAttr arg) {
  SIMDType simdType = getInferredResultType(arg);
  if (!simdType) {
    emitError() << "failed to infer the equivalent simd type for "
                << arg.getType();
    return {};
  }
  return getChecked(emitError, arg.getContext(), arg, simdType);
}

bool CastFromBuiltinAttr::isConstant() const {
  // We can not fold cast_from/to kgen.unknown, yet kgen.unknown is a constant.
  return ParameterAttr::isSimpleConstant(getArg());
}

LogicalResult
CastFromBuiltinAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                            TypedAttr value, SIMDType out_type) {
  return KGEN::verifyConversionCast(
      [emitError](StringRef msg) { return emitError() << msg; }, out_type,
      value.getType(), /*fromSimd=*/false);
}

TypedAttr CastToBuiltinAttr::get(MLIRContext *ctx, TypedAttr arg,
                                 Type out_type) {
  // If this is a known constant SIMD value, fold this directly to its
  // equivalent MLIR-typed value.
  if (auto fold = KGEN::foldCastToBuiltin(arg, out_type))
    if (auto ret = dyn_cast<TypedAttr>(cast<Attribute>(fold)))
      return ret;

  // Sink the cast into the operands of a `cond` parameter expression.
  // This mirrors the canonicalization of `cast_from_builtin` to ensure that
  // `to_builtin(cond(c, from_builtin(x), from_builtin(y)))` folds
  // back to `cond(c, x, y)`.
  if (auto expr = dyn_cast<ParamOperatorAttr>(arg)) {
    if (expr.getOpcode() == POC::Cond) {
      return ParamOperatorAttr::get(
          POC::Cond,
          {
              expr.getOperand(0),
              CastToBuiltinAttr::get(ctx, expr.getOperand(1), out_type),
              CastToBuiltinAttr::get(ctx, expr.getOperand(2), out_type),
          });
    }
  }
  return Base::get(ctx, arg, out_type);
}

TypedAttr
CastToBuiltinAttr::getChecked(function_ref<InFlightDiagnostic()> emitError,
                              MLIRContext *context, TypedAttr value,
                              Type out_type) {
  if (failed(verify(emitError, value, out_type)))
    return {};
  return CastToBuiltinAttr::get(context, value, out_type);
}

Type CastToBuiltinAttr::getInferredResultType(TypedAttr arg) {
  auto simdType = sugarDynCast<SIMDType>(arg.getType());
  if (!simdType || !simdType.getResolvedDType() || !simdType.getResolvedSize())
    return {};

  KGENDType dtype = *simdType.getResolvedDType();
  Type builtinType = dtype.getEquivalentBuiltinType(arg.getContext());
  if (!builtinType)
    return {};

  // SIMDType -> VectorType conversion.
  if (1 != *simdType.getResolvedSize())
    builtinType = VectorType::get(*simdType.getResolvedSize(), builtinType);

  return builtinType;
}

TypedAttr CastToBuiltinAttr::get(TypedAttr arg) {
  Type builtinType = getInferredResultType(arg);
  if (!builtinType)
    return {};
  return CastToBuiltinAttr::get(arg, builtinType);
}

TypedAttr
CastToBuiltinAttr::getChecked(function_ref<InFlightDiagnostic()> emitError,
                              TypedAttr arg) {
  // Distinguish the two failure modes for a useful diagnostic.
  auto simdType = sugarDynCast<SIMDType>(arg.getType());
  if (!simdType || !simdType.getResolvedDType() ||
      !simdType.getResolvedSize()) {
    emitError() << "can not infer the equivalent builtin type from "
                   "non-simd type or unresolved SIMD type: "
                << arg.getType();
    return {};
  }

  Type builtinType = getInferredResultType(arg);
  if (!builtinType) {
    emitError() << "failed to infer the equivalent builtin type for "
                << arg.getType();
    return {};
  }

  return getChecked(emitError, arg.getContext(), arg, builtinType);
}

bool CastToBuiltinAttr::isConstant() const {
  return ParameterAttr::isSimpleConstant(getArg());
}

LogicalResult
CastToBuiltinAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                          TypedAttr value, Type out_type) {
  if (!isa<SIMDType>(value.getType()))
    return emitError() << "Invalid operand type: must be SIMDType";
  return KGEN::verifyConversionCast(
      [emitError](StringRef msg) { return emitError() << msg; },
      cast<SIMDType>(value.getType()), out_type, /*fromSimd=*/true);
}

//===----------------------------------------------------------------------===//
// LLVMBitcodeLibAttr
//===----------------------------------------------------------------------===//

LogicalResult LLVMBitcodeLibAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError, BoolAttr used,
    Attribute library) {
  // Verify that the library attribute is either StringAttr (for file paths)
  // or DenseResourceElementsAttr (for package bitcode).
  if (!isa<StringAttr>(library) && !isa<DenseResourceElementsAttr>(library)) {
    return emitError() << "library attribute must be either StringAttr "
                          "(for file paths) or DenseResourceElementsAttr "
                          "(for package bitcode)";
  }
  return success();
}

//===----------------------------------------------------------------------===//
// LLVMBitcodeLibArrayAttr
//===----------------------------------------------------------------------===//

void LLVMBitcodeLibArrayAttr::externalize(
    llvm::SmallVector<std::pair<bool, mlir::Attribute>> &result) const {
  result.clear();
  for (auto libAttr : getValue())
    result.emplace_back(libAttr.getUsed().getValue(), libAttr.getLibrary());
}

//===----------------------------------------------------------------------===//
// SugarAttr
//===----------------------------------------------------------------------===//

mlir::OpAsmAliasResult SugarAttr::getAlias(raw_ostream &os) const {
  // If this is a ParamType wrapping a simple SugarAttr then use an alias based
  // on the alias name to significantly compact the type reference.
  if (getKind() == SugarKind::Alias)
    if (auto dre = dyn_cast<ParamDeclRefAttr>(getSugared())) {
      auto name = dre.getName().strref();
      // Remove mangling.
      name = name.take_front(name.find('`'));
      if (!name.empty()) {
        os << "alias_" << name;
        return mlir::OpAsmAliasResult::OverridableAlias;
      }
    }
  return mlir::OpAsmAliasResult::NoAlias;
}

/// Return the strongest form of sugar that the specified result should be
/// elided for.
///
/// This is designed to align with ASTPrinter, but needs to be here as part of
/// Sugar building, because we want this to simplify sugar when parameter values
/// are bound to concrete things.  For example we want to maintain "x+y" as
/// sugar, but fold it to "4" when 3 and 1 are substituted in.
static std::optional<SugarKind> canElideSugarFor(TypedAttr attr) {
  // If we folded this to a reference to another declaration, just use it.
  if (isa<ParamDeclRefAttr>(attr))
    return SugarKind::AlwaysInlineBuiltin;

  // Never sugar low-level MLIR integer literals.  They are internal
  // implementation details of low-level types, not something we want to expose
  // to Mojo programmers.
  if (isa<IntegerAttr>(attr))
    return SugarKind::AlwaysInlineBuiltin;

  // Anything that resolves into a SingletonAttr is a struct with no state.  All
  // the computation is happening in the type domain, as in the literal types.
  if (isa<SingletonAttr>(attr))
    return SugarKind::AlwaysInlineBuiltin;

  // Otherwise, see if the LIT type knows how to elide itself.  LIT::StructType
  // knows how to print literals for Int, IntegerLiteral, etc.
  if (auto sugarItf = sugarDynCast<SugaredTypeInterface>(attr.getType()))
    return sugarItf.canElideSugarFor(attr);

  return {};
}

static ParseResult parseSugarAttr(AsmParser &p, SugarKind &kind,
                                  StringAttr &memberName, TypedAttr &sugared,
                                  TypedAttr &original, TypedAttr &canonical) {
  FailureOr<SugarKind> kindResult = mlir::FieldParser<SugarKind>::parse(p);
  if (failed(kindResult))
    return failure();
  kind = *kindResult;

  if (kind == SugarKind::MemberAlias) {
    if (p.parseComma() || p.parseAttribute(memberName))
      return failure();
  }

  Type type;
  if (p.parseComma() || p.parseType(type) || p.parseComma() ||
      parseParamValue(p, sugared, type) || p.parseComma() ||
      parseParamValue(p, original, type))
    return failure();

  canonical = getCanonicalAttr(original);
  return success();
}

static void printSugarAttr(AsmPrinter &p, SugarKind kind, StringAttr memberName,
                           TypedAttr sugared, TypedAttr original,
                           TypedAttr canonical) {
  p.printStrippedAttrOrType(kind);
  if (kind == SugarKind::MemberAlias) {
    p << ", " << memberName;
  }

  p << ", ";
  p.printType(sugared.getType());
  p << ", ";
  printParamValue(p, sugared);
  p << ", ";
  printParamValue(p, original);
  // The canonical value is rebuilt as needed.
}

TypedAttr SugarAttr::get(MLIRContext *context, SugarKind kind,
                         StringAttr memberName, TypedAttr sugared,
                         TypedAttr expanded, TypedAttr canonical) {
  // The two operand types must match otherwise this won't round-trip
  // correctly.
  assert(sugared.getType() == expanded.getType() &&
         "SugarAttr sugared and original types must match");
  assert((kind == SugarKind::MemberAlias && memberName) ||
         (kind != SugarKind::MemberAlias && !memberName) &&
             "memberName should be specified for MemberAlias only");

  // This method gets called by client doing general structural replacements,
  // e.g. a parameter with an arbitrary attribute.  This can turn canonical
  // forms to non-canonical and visa-versa, so always recompute the canonical
  // pointer.
  canonical = getCanonicalAttr(expanded);

  // If we shouldn't maintain type sugar for this, then just return the
  // canonicalized form. We strip sugar for always_inline builtin calls that
  // simplify down to something simple like "42". We don't want to maintain the
  // call sugar for things like 4+5 because it just gets in the way.
  //
  // This is also important for reducing the size of the IR, making it more
  // readable and the compiler faster for primitive things like origins.
  if (auto shouldElide = canElideSugarFor(expanded))
    if ((int)*shouldElide >= (int)kind)
      return canonical;

  // We want nested aliases in types to survive, but all other opaque
  // sugar kinds can be stripped to simplify things.
  if (kind <= SugarKind::Preserved && !isa<TypeParamAttr>(expanded))
    expanded = ParamOperatorAttr::getRebind(canonical, sugared.getType());

  return Base::get(sugared.getContext(), kind, memberName, sugared, expanded,
                   canonical);
}

Type SugarAttr::getMemberAliasType() const {
  return ParamType::get(getSugared());
}

ParamDeclRefAttr SugarAttr::getAliasDeclRef() const {
  switch (getKind()) {
  case SugarKind::Alias:
    return dyn_cast<ParamDeclRefAttr>(getSugared());
  case SugarKind::Preserved:
    // `BindParamsAttr::get` may rebind the application to the requested type.
    if (auto bindParams = dyn_cast<BindParamsAttr>(
            ParamOperatorAttr::stripRebind(getSugared())))
      return dyn_cast<ParamDeclRefAttr>(bindParams.getGenerator());
    return {};
  default:
    return {};
  }
}

TypedAttr SugarAttr::getMemberAlias(Type type, StringAttr memberName,
                                    TypedAttr original) {
  return get(type.getContext(), SugarKind::MemberAlias, memberName,
             TypeParamAttr::get(type, original.getType()), original);
}

Type SugarAttr::getType() const { return getSugared().getType(); }

/// Remove any top-level sugar nodes from this type, but don't fully
/// canonicalize it.
TypedAttr SugarAttr::strip(TypedAttr value, bool keepOpaque) {
  if (!value)
    return {};

  while (auto sugar = dyn_cast<SugarAttr>(value)) {
    // Keep opaque sugar kinds if requested. These are implementation details
    // that should not produce "aka" notes in diagnostics.
    if (sugar.getKind() <= SugarKind::Preserved && keepOpaque)
      break;
    value = sugar.getExpanded();
  }
  return value;
}

Type SugarAttr::strip(Type type, bool keepOpaque) {
  if (!type)
    return {};
  // Sugar for a type will be wrapped in a ParamType converting the attr into
  // the type domain.
  if (auto paramRef = dyn_cast<ParamType>(type))
    if (isa<SugarAttr>(paramRef.getParam())) {
      // Strip the attr inside the ParamType if it is sugar.
      type = ParamType::get(strip(paramRef.getParam(), keepOpaque));
      // ParamType::get has some canonicalizations that can expose nested sugar.
      // Make sure to remove them as well.
      return strip(type);
    }
  return type;
}

Attribute SugarAttr::strip(Attribute value, bool keepOpaque) {
  if (auto typedAttr = dyn_cast<TypedAttr>(value))
    return SugarAttr::strip(typedAttr, keepOpaque);
  return value;
}

/// Return true if the specified value has top level SugarAttr.  Nested
/// sugar isn't processed here.
bool SugarAttr::hasTopLevelSugar(Type type) {
  if (auto paramRef = dyn_cast_if_present<ParamType>(type))
    return isa<SugarAttr>(paramRef.getParam());
  return false;
}

static Attribute getLocalCanonical(Attribute attr) {
  // A failed expression emission is a null attribute; there is nothing to
  // canonicalize.
  if (!attr)
    return {};

  // SugarAttr maintains its canonical form directly so we don't need to walk.
  if (auto sugar = dyn_cast<SugarAttr>(attr))
    return sugar.getCanonical();
  return {};
}

static Type getLocalCanonical(Type type) {
  // FIXME: Why is this getting called with null types?
  if (!type)
    return {};

  // Otherwise, see if the LIT type knows how to elide itself.
  if (auto sugarItf = dyn_cast<KGEN::SugaredTypeInterface>(type))
    return sugarItf.getCachedCanonicalType();

  return {};
}

namespace {
class Canonicalizer : public ParameterReplacer<Canonicalizer> {
  template <typename T>
  std::conditional_t<std::is_base_of_v<Type, T>, Type, Attribute>
  doReplace(T value, size_t depth) {
    // If this type has a canonical cache pointer, use it.
    if (auto can = getLocalCanonical(value))
      return can;

    // Walking is repeated for the same value many times; cache across calls.
    using Base =
        std::conditional_t<std::is_base_of_v<Type, T>, Type, Attribute>;
    MLIRContext *context = value.getContext();
    return Base::getFromOpaquePointer(CompilerCaches::getOrCompute(
        context, &CompilerCaches::canonical, value.getAsOpaquePointer(), [&] {
          Base result = rebuildUncached(value, depth);
          // A canonical form is its own canonical form.
          if (result != Base(value))
            CompilerCaches::insert(context, &CompilerCaches::canonical,
                                   result.getAsOpaquePointer(),
                                   result.getAsOpaquePointer());
          return result.getAsOpaquePointer();
        }));
  }

  /// Recursively walks `value` and rebuilds it with canonicalized subelements.
  /// Does not consult the cache; only `doReplace` calls it.
  template <typename T>
  std::conditional_t<std::is_base_of_v<Type, T>, Type, Attribute>
  rebuildUncached(T value, size_t depth) {
    using Base =
        std::conditional_t<std::is_base_of_v<Type, T>, Type, Attribute>;
    SmallVector<Attribute, 16> newAttrs;
    SmallVector<Type, 16> newTypes;
    bool changed = false;
    auto walkFn = [&](auto value, SmallVectorImpl<decltype(value)> &values) {
      auto newValue = this->replaceImpl(value, depth);
      changed |= newValue != value;
      values.push_back(newValue);
    };
    value.walkImmediateSubElements(
        [&](Attribute attr) { walkFn(attr, newAttrs); },
        [&](Type type) { walkFn(type, newTypes); });
    return changed ? Base(value.replaceImmediateSubElements(newAttrs, newTypes))
                   : Base(value);
  }

  friend class ParameterReplacer<Canonicalizer>;
};
}; // end anonymous namespace

/// Given an attribute or type, return the "canonical" version of the attribute
/// with all type sugar removed.
TypedAttr KGEN::getCanonicalAttr(TypedAttr src) {
  // If this is locally and obviously canonical, then just return it.
  if (auto local = getLocalCanonical(src))
    return cast<TypedAttr>(local);
  return Canonicalizer().replace(src);
}

Attribute KGEN::getCanonicalAttr(Attribute src) {
  // If this is locally and obviously canonical, then just return it.
  if (auto local = getLocalCanonical(src))
    return local;
  return Canonicalizer().replace(src);
}

Type KGEN::getCanonicalType(Type src) {
  // If this is locally and obviously canonical, then just return it.
  if (auto local = getLocalCanonical(src))
    return local;
  return Canonicalizer().replace(src);
}

/// Return true if the specified types are canonically equal.
bool KGEN::isEqualCanon(Type t1, Type t2) {
  if (t1 == t2)
    return true;
  return getCanonicalType(t1) == getCanonicalType(t2);
}

bool KGEN::isEqualCanon(TypedAttr ta1, TypedAttr ta2) {
  if (ta1 == ta2)
    return true;
  return getCanonicalAttr(ta1) == getCanonicalAttr(ta2);
}

bool KGEN::isSugarOnlyRebind(TypedAttr attr) {
  auto rebind = sugarDynCast<ParamOperatorAttr>(attr);
  // FIXME(MOCO-5297): Recognize sugar-only rebinds structurally.
  return rebind && rebind.getOpcode() == POC::Rebind &&
         isEqualCanon(rebind.getOperand(0).getType(), rebind.getType());
}

TypedAttr KGEN::stripIdentityWrappers(TypedAttr attr) {
  while (true) {
    TypedAttr stripped = ParamOperatorAttr::stripRebind(attr);
    stripped = UpcastAttr::strip(stripped);
    stripped = DowncastAttr::strip(stripped);
    stripped = ExtensionAttr::strip(stripped);
    if (stripped == attr)
      return attr;
    attr = stripped;
  }
}

//===----------------------------------------------------------------------===//
// DTypeValue
//===----------------------------------------------------------------------===//

DTypeValue::DTypeValue(APSInt value, KGENDType dtype)
    : data(std::move(value)), dtype(dtype) {
  data.setIsUnsigned(dtype.isUInt());
  assert(dtype.isAddress() || dtype.isIndex() || dtype.isUIndex() ||
         data.getBitWidth() == dtype.getWidthInBits());
}

DTypeValue::DTypeValue(APInt data, KGENDType dtype)
    : DTypeValue(APSInt(std::move(data)), dtype) {}

DTypeValue::DTypeValue(APFloat value, KGENDType dtype)
    : DTypeValue(value.bitcastToAPInt(), dtype) {
  assert(dtype.getFloatSemantics());
}

DTypeValue::DTypeValue(bool value, KGENDType dtype)
    : DTypeValue(APInt(8, value), dtype) {
  assert(dtype.isBool());
}

DTypeValue::DTypeValue(int64_t value, KGENDType dtype)
    : DTypeValue(APInt(64, value), dtype) {}

APSInt DTypeValue::getIntVal() const {
  assert(dtype.isIntLike());
  return data;
}

APFloat DTypeValue::getFloatVal() const {
  auto *sem = dtype.getFloatSemantics();
  assert(sem && "not a float type");
  return APFloat(*sem, data);
}

bool DTypeValue::getBoolVal() const {
  assert(dtype.isBool());
  return data.isOne();
}

int64_t DTypeValue::getIndexVal() const {
  assert(dtype.isIndex() || dtype.isUIndex() || dtype.isAddress());
  return dtype.isIndex() ? data.getSExtValue() : data.getZExtValue();
}

namespace M::KGEN {
/// Provide the ability to hash values for attribute uniquing.
inline llvm::hash_code hash_value(const DTypeValue &value) {
  // operator== ignores bit width, so equal values of different widths must
  // hash equally.
  const APSInt &data = value.getData();
  APInt normalized = data.isSigned()
                         ? data.sextOrTrunc(64)
                         : data.zextOrTrunc(std::max(data.getActiveBits(), 1u));
  return hash_combine(normalized, value.getDType().getValue());
}
} // namespace M::KGEN

//===----------------------------------------------------------------------===//
// DTypeValue parser/printer helpers
//===----------------------------------------------------------------------===//

/// Parse a value of a particular DType. If `optionalParse` is set and no valid
/// token was found, then `std::nullopt` is returned. Otherwise, the parser
/// emits and error and returns `failure`.
template <bool optionalParse>
static std::conditional_t<optionalParse, std::optional<FailureOr<DTypeValue>>,
                          FailureOr<DTypeValue>>
parseDTypeValue(AsmParser &p, KGENDType dtype) {
  llvm::SMLoc loc = p.getCurrentLocation();

  // Handle integers.
  if (dtype.isInt()) {
    APInt apInt;
    if constexpr (optionalParse) {
      OptionalParseResult result = p.parseOptionalInteger(apInt);
      if (!result.has_value())
        return std::nullopt;
      if (failed(*result))
        return failure();
    } else {
      if (p.parseInteger(apInt))
        return failure();
    }
    APSInt apsInt(std::move(apInt), /*isUnsigned=*/dtype.isUInt());
    APSInt fitted = apsInt.extOrTrunc(dtype.getIntegerWidthInBits());
    if (fitted.extOrTrunc(apsInt.getBitWidth()) != apsInt) {
      SmallVector<char, 256> strVal;
      apsInt.toString(strVal);
      p.emitError(loc, "integer value doesn't fit into ")
          << dtype.getIntegerWidthInBits()
          << " bits: " << StringRef(strVal.data(), strVal.size());
      return failure();
    }
    return DTypeValue(std::move(fitted), dtype);
  }

  // Handle floats.
  if (dtype.isFloat()) {
    std::string strVal;
    if constexpr (optionalParse) {
      if (p.parseOptionalString(&strVal))
        return std::nullopt;
    } else {
      if (p.parseString(&strVal))
        return failure();
    }
    auto *semantics = dtype.getFloatSemantics();
    if (!semantics) {
      p.emitError(loc, "unknown float semantics for type");
      return failure();
    }

    APFloat apFp(*semantics);
    llvm::Expected<APFloat::opStatus> status =
        apFp.convertFromString(strVal, APFloat::rmNearestTiesToEven);
    if (llvm::errorToBool(status.takeError())) {
      p.emitError(loc, "failed to parse floating point value");
      return failure();
    }
    if (*status != APFloat::opOK && !(*status & APFloat::opInexact)) {
      SmallVector<char> c;
      apFp.toString(c);
      p.emitError(loc, "cannot convert ")
          << strVal << " to " << dtype.getAsString() << ": got "
          << StringRef(c.data(), c.size());
      return failure();
    }
    return DTypeValue(apFp, dtype);
  }

  // Handle bools.
  if (dtype.isBool()) {
    if (succeeded(p.parseOptionalKeyword("true")))
      return DTypeValue(true, dtype);
    if (succeeded(p.parseOptionalKeyword("false")))
      return DTypeValue(false, dtype);
    if constexpr (optionalParse)
      return std::nullopt;
    else
      return p.emitError(loc, "expected 'true' or 'false' for bool literal");
  }

  // Handle indices.
  assert(dtype.isIndex() || dtype.isUIndex() || dtype.isAddress());
  int64_t indexVal;
  if constexpr (optionalParse) {
    OptionalParseResult result;
    if (dtype.isIndex())
      result = p.parseOptionalInteger(indexVal);
    else
      result = p.parseOptionalInteger(reinterpret_cast<uint64_t &>(indexVal));
    if (!result.has_value())
      return std::nullopt;
    if (failed(*result))
      return failure();
  } else {
    if (dtype.isIndex()) {
      if (p.parseInteger(indexVal))
        return failure();
    } else {
      if (p.parseInteger(reinterpret_cast<uint64_t &>(indexVal)))
        return failure();
    }
  }
  return DTypeValue(indexVal, dtype);
}

//===----------------------------------------------------------------------===//
// SIMDAttrStorage / ODS Boilerplate
//===----------------------------------------------------------------------===//

namespace M::KGEN::detail {
/// Custom storage class that allocates and owns the `DTypeValue` instances in
/// an `OwningArrayRef`, because they are not POD.
struct SIMDAttrStorage : public mlir::AttributeStorage {
  using KeyTy = std::tuple<ArrayRef<DTypeValue>, SIMDType>;
  SIMDAttrStorage(SmallVector<DTypeValue> values, SIMDType type)
      : values(std::move(values)), type(type) {}

  KeyTy getAsKey() const { return KeyTy(values, type); }
  bool operator==(const KeyTy &key) const {
    return std::tie(values, type) == key;
  }
  static llvm::hash_code hashKey(const KeyTy &key) {
    return llvm::hash_combine(std::get<0>(key), std::get<1>(key));
  }
  static SIMDAttrStorage *construct(mlir::AttributeStorageAllocator &allocator,
                                    KeyTy &&key) {
    return new (allocator.allocate<SIMDAttrStorage>()) SIMDAttrStorage(
        SmallVector<DTypeValue>(std::get<0>(key)), std::get<1>(key));
  }

  SmallVector<DTypeValue> values;
  SIMDType type;
};
} // namespace M::KGEN::detail

ArrayRef<DTypeValue> SIMDAttr::getValues() const { return getImpl()->values; }
SIMDType SIMDAttr::getType() const { return getImpl()->type; }

//===----------------------------------------------------------------------===//
// SIMDAttr
//===----------------------------------------------------------------------===//

LogicalResult SIMDAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                               ArrayRef<DTypeValue> values, SIMDType type) {
  std::optional<KGENDType> dtype = type.getResolvedDType();
  std::optional<int64_t> size = type.getResolvedSize();
  if (!dtype || !size)
    return emitError() << "SIMD attribute requires fully-resolved SIMD type";
  if (static_cast<int64_t>(values.size()) != *size)
    return emitError() << "wrong number of elements, got " << values.size()
                       << " but expected " << *size;
  if (!llvm::all_of(values, [&](const DTypeValue &value) {
        return value.getDType() == *dtype;
      }))
    return emitError() << "all elements must have dtype "
                       << dtype->getAsString() << " but the first element is "
                       << values[0].getDType().getAsString();
  return success();
}

/// Value is a constant by definition.
bool SIMDAttr::isConstant() const { return true; }

bool SIMDAttr::isLessThan(Attribute rhs) const {
  auto other = ::cast<SIMDAttr>(rhs);
  if (getType() != other.getType())
    return ParameterAttr::compareSubElements(getType(), other.getType());

  // Lane data isn't an MLIR sub-element. Compare it with the same width
  // independence as DTypeValue equality, including for target-sized indices.
  for (auto [a, b] : llvm::zip_equal(getValues(), other.getValues()))
    if (int cmp = APSInt::compareValues(a.getData(), b.getData()))
      return cmp < 0;
  return false;
}

/// Returns `intVal` as a value of the dtype of `type`.
static DTypeValue getIntScalar(uint64_t intVal, SIMDType type) {
  KGENDType dtype = *type.getResolvedDType();
  return DTypeValue(APInt(dtype.getWidthInBits(nullptr), intVal), dtype);
}

SIMDAttr SIMDAttr::get(uint64_t intVal, SIMDType type) {
  return SIMDAttr::get(getIntScalar(intVal, type), type);
}

SIMDAttr SIMDAttr::getChecked(function_ref<InFlightDiagnostic()> emitError,
                              uint64_t intVal, SIMDType type) {
  return SIMDAttr::getChecked(emitError, getIntScalar(intVal, type), type);
}

/// Create a "zero" value initialized to 0, 0.0, false, etc.  NOTE: This can
/// return null if the SIMD type is parametric or we don't know how to make a
/// zero value of the specified dtype.
SIMDAttr SIMDAttr::getZeroValue(SIMDType type) {
  auto optDT = type.getResolvedDType();
  auto optSize = type.getResolvedSize();
  if (!optDT || !optSize)
    return {};
  auto dtype = optDT.value();

  std::optional<DTypeValue> zeroValue;
  if (dtype.isBool()) {
    zeroValue = DTypeValue(false, dtype);
  } else if (dtype.isInt()) {
    APSInt aps(dtype.getIntegerWidthInBits(), /*isUnsigned=*/dtype.isUInt());
    zeroValue = DTypeValue(aps, dtype);
  } else if (dtype.isIndex() || dtype.isUIndex() || dtype.isAddress()) {
    // Zero doesn't depend on the target's index bit width.
    zeroValue = DTypeValue(int64_t{0}, dtype);
  } else if (auto *sem = dtype.getFloatSemantics()) {
    zeroValue = DTypeValue(APFloat::getZero(*sem), dtype);
  }

  if (!zeroValue)
    return {};

  SmallVector<DTypeValue> elements(optSize.value(), zeroValue.value());
  return SIMDAttr::get(elements, type);
}

/// Create a bool scalar value
SIMDAttr SIMDAttr::getScalarBool(MLIRContext *ctx, bool value) {
  return SIMDAttr::get(ctx, DTypeValue(value, KGENDType::kBool));
}

SIMDAttr SIMDAttr::getScalarIndex(MLIRContext *ctx, int64_t value) {
  return SIMDAttr::get(ctx, DTypeValue(value, KGENDType::index));
}

bool SIMDAttr::getAsBool() const {
  assert(isScalarOf<KGENDType::kBool>(getType()));
  return getValues().front().getBoolVal();
}

//===----------------------------------------------------------------------===//
// SIMDSplatAttr
//===----------------------------------------------------------------------===//

TypedAttr SIMDSplatAttr::get(MLIRContext *ctx, TypedAttr arg,
                             SIMDType outType) {
  // Fold if possible
  if (auto fold = KGEN::foldSIMDSplat(/*scalarVal=*/{}, arg, outType))
    if (auto ret = dyn_cast<TypedAttr>(cast<Attribute>(fold)))
      return ret;
  return Base::get(ctx, arg, outType);
}

TypedAttr
SIMDSplatAttr::getChecked(function_ref<InFlightDiagnostic()> emitError,
                          MLIRContext *context, TypedAttr value,
                          SIMDType outType) {
  if (failed(verify(emitError, value, outType)))
    return {};
  return SIMDSplatAttr::get(context, value, outType);
}

bool SIMDSplatAttr::isConstant() const { return false; }

LogicalResult
SIMDSplatAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                      TypedAttr value, SIMDType outType) {
  auto simdType = dyn_cast<SIMDType>(value.getType());
  if (!simdType)
    return emitError() << "requires a SIMD-type operand";

  auto splatDType = outType.getResolvedDType();
  auto valueDType = simdType.getResolvedDType();
  if (splatDType && valueDType && splatDType != valueDType) {
    return emitError() << "mismatch between value type '"
                       << valueDType->getAsString()
                       << "' and splat element type '"
                       << splatDType->getAsString() << "'";
  }

  return success();
}

//===----------------------------------------------------------------------===//
// custom<DTypeValues>
//===----------------------------------------------------------------------===//

/// Parse a list of dtype values.
static ParseResult parseDTypeValues(AsmParser &p,
                                    SmallVector<DTypeValue> &values,
                                    KGENDType dtype, int64_t size) {
  auto parseElt = [&](int64_t) -> ParseResult {
    FailureOr<DTypeValue> value =
        parseDTypeValue</*optionalParse=*/false>(p, dtype);
    if (failed(value))
      return failure();
    values.push_back(*value);
    return success();
  };
  return failableInterleave(llvm::seq<int64_t>(0, size), parseElt,
                            [&] { return p.parseComma(); });
}

/// Print a single DType value.
static void printDTypeValue(AsmPrinter &p, const DTypeValue &value,
                            KGENDType dtype) {
  if (dtype.isInt()) {
    p << value.getIntVal();
  } else if (dtype.isFloat()) {
    SmallString<256> strVal;
    value.getFloatVal().toString(strVal);
    p << '"' << StringRef(strVal.data(), strVal.size()) << '"';
  } else if (dtype.isBool()) {
    p << (value.getBoolVal() ? "true" : "false");
  } else {
    assert(dtype.isIndex() || dtype.isUIndex() || dtype.isAddress());
    if (dtype.isIndex())
      p << value.getIndexVal();
    else
      p << uint64_t(value.getIndexVal());
  }
}

static void printDTypeValues(AsmPrinter &p, ArrayRef<DTypeValue> values,
                             SIMDType type) {
  KGENDType dtype = *type.getResolvedDType();
  llvm::interleaveComma(values, p, [&](const DTypeValue &value) {
    printDTypeValue(p, value, dtype);
  });
}

/// Parse a splat or a list of values delimited as by `<` and `>`. If
/// `optionalParse` is set and no valid tokens were found, then `std::nullopt`
/// is returned, otherwise failure.
template <bool optionalParse>
static std::conditional_t<optionalParse, OptionalParseResult, ParseResult>
parseSplatOrVector(AsmParser &p, SmallVector<DTypeValue> &values,
                   SIMDType type) {
  std::optional<KGENDType> dtype = type.getResolvedDType();
  std::optional<int64_t> size = type.getResolvedSize();
  auto checkDType = [&]() -> ParseResult {
    if (dtype->isInt() || dtype->getFloatSemantics() || dtype->isBool() ||
        dtype->isIndex() || dtype->isUIndex() || dtype->isAddress())
      return success();
    return p.emitError(
        p.getCurrentLocation(),
        "only integer, float, bool, and index dtype constants can be parsed");
  };

  if (dtype && size) {
    if (checkDType())
      return failure();
    std::optional<FailureOr<DTypeValue>> splat =
        parseDTypeValue</*optionalParse=*/true>(p, *dtype);
    if (splat.has_value()) {
      if (failed(*splat))
        return failure();
      values.assign(*size, **splat);
      return mlir::success();
    }
  }

  if constexpr (optionalParse) {
    if (p.parseOptionalLess())
      return std::nullopt;
  } else {
    if (p.parseLess())
      return failure();
  }

  if (!dtype || !size)
    return p.emitError(p.getCurrentLocation(),
                       "SIMD constant requires a concrete type");
  if (checkDType())
    return failure();

  if (failed(parseDTypeValues(p, values, *dtype, *size)))
    return failure();
  return p.parseGreater();
}

/// Print the values of a SIMD vector as either a splat if they're all the same
/// or a list of values delimited by `<` and `>`.
template <bool inAttr>
static void printSplatOrVector(AsmPrinter &p, ArrayRef<DTypeValue> values,
                               SIMDType type) {
  if (!values.empty() && llvm::all_equal(values)) {
    if constexpr (inAttr)
      p << ' ';
    printDTypeValue(p, values.front(), values.front().getDType());
    return;
  }

  p << '<';
  printDTypeValues(p, values, type);
  p << '>';
}

void KGEN::printDTypeValue(raw_ostream &os, const DTypeValue &value,
                           KGENDType dtype) {
  if (dtype.isInt())
    os << value.getIntVal();
  else if (dtype.isFloat()) {
    SmallString<64> s;
    value.getFloatVal().toString(s);
    os << s;
  } else if (dtype.isBool())
    os << (value.getBoolVal() ? "True" : "False");
  else if (dtype.isIndex())
    os << value.getIndexVal();
  else {
    assert(dtype.isUIndex() || dtype.isAddress());
    os << static_cast<uint64_t>(value.getIndexVal());
  }
}

void KGEN::printDTypeValues(raw_ostream &os, ArrayRef<DTypeValue> values,
                            KGENDType dtype) {
  if (values.size() == 1) {
    printDTypeValue(os, values[0], dtype);
  } else {
    os << "[";
    llvm::interleaveComma(values, os, [&](const DTypeValue &v) {
      printDTypeValue(os, v, dtype);
    });
    os << "]";
  }
}

/// Custom directive parse hook for SIMDAttr assembly format.
static ParseResult
parseSIMDValues(AsmParser &p, SmallVector<DTypeValue> &values, SIMDType type) {
  return parseSplatOrVector</*optionalParse=*/false>(p, values, type);
}

/// Custom directive print hook for SIMDAttr assembly format.
static void printSIMDValues(AsmPrinter &p, ArrayRef<DTypeValue> values,
                            SIMDType type) {
  printSplatOrVector</*inAttr=*/true>(p, values, type);
}

OptionalParseResult SIMDType::parseValue(AsmParser &p, TypedAttr &value) const {
  SmallVector<DTypeValue> values;
  OptionalParseResult result =
      parseSplatOrVector</*optionalParse=*/true>(p, values, *this);
  if (result.has_value() && succeeded(*result))
    value = SIMDAttr::get(values, *this);
  return result;
}

LogicalResult SIMDType::printValue(AsmPrinter &p, TypedAttr value,
                                   KGENParamPrinter &printer) const {
  auto simd = ::dyn_cast<SIMDAttr>(value);
  if (!simd)
    return failure();

  printSplatOrVector</*inAttr=*/false>(p, simd.getValues(), *this);
  return mlir::success();
}

//===----------------------------------------------------------------------===//
// ODS-Generated Definitions
//===----------------------------------------------------------------------===//

#define GET_ATTRDEF_CLASSES
#include "Mojo/KGENDialect/KGENAttrs.cpp.inc"
