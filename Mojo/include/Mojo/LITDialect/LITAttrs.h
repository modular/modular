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

#ifndef KGEN_LITDIALECT_LITATTRS_H
#define KGEN_LITDIALECT_LITATTRS_H

#include "Mojo/KGENDialect/KGENAttrInterfaces.h"
#include "Mojo/KGENDialect/KGENAttrs.h"
#include "Support/LLVMCompilerForwardDecls.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/Support/Regex.h"

namespace M::KGEN {
class AnyFnPtrType;
class ParamListType;
class GeneratorType;
class NoneType;
namespace LIT {
class ModuleType;
class StructMetaType;
class StructType;
class OriginType;
class OriginSetType;
class RefPackType;
class TraitType;
class StructFieldOp;
class FnOriginMetadataAttr;
class FnTypeGeneratorType;
class CachedOriginFinder;
} // namespace LIT
} // namespace M::KGEN

#pragma GCC visibility push(default)
#include "Mojo/LITDialect/LITEnums.h.inc"
#pragma GCC visibility pop

#define GET_ATTRDEF_CLASSES
#pragma GCC visibility push(default)
#include "Mojo/LITDialect/LITAttrs.h.inc"
#pragma GCC visibility pop

namespace M::KGEN::LIT {

/// Given a list of operations, create an array of bools (as a mask) indicating
/// variadic parameters in their concatenated list of parameter declarations.
/// The given operations must all implement DeclInterface.
SmallVector<VariadicKind>
getContextualVariadicParams(ArrayRef<Operation *> ops);

/// This digs in and unpacks all of the origin references in the specified
/// TypedAttr, unpacking unions.
///
/// This invokes the specified closure on each origin element.
template <typename T>
static inline void processOriginUnionElts(TypedAttr origin, T &&fn) {
  if (auto sugar = dyn_cast<SugarAttr>(origin))
    origin = sugar.getCanonical();

  // Expand origin unions into their members, we know they will canonicalize
  // nested unions into a single one.
  if (auto unionAttr = dyn_cast<OriginUnionAttr>(origin)) {
    for (auto elt : unionAttr.getOperands())
      fn(elt);
    return;
  }

  fn(origin);
}

//===----------------------------------------------------------------------===//
// StructTypeGenerator
//===----------------------------------------------------------------------===//

/// A view of a `GeneratorAttr` whose body is a struct type: a struct referenced
/// without all of its parameters, like `List` for `List[T]`.
class StructTypeGenerator {
public:
  StructTypeGenerator() = default;
  /// Wraps `attr`, which must be null or a `GeneratorAttr` wrapping a struct
  /// type.
  /*implicit*/ StructTypeGenerator(TypedAttr attr);

  /// Wraps `attr` if it is a `GeneratorAttr` wrapping a struct type.
  static StructTypeGenerator dynCast(Attribute attr);
  /// Wraps the parameter of `type` if `type` is a `ParamType` over a
  /// `GeneratorAttr` wrapping a struct type.
  static StructTypeGenerator dynCast(Type type);

  /// Like `dynCast`, but asserts that the input is a struct type generator.
  static StructTypeGenerator cast(Attribute attr);
  static StructTypeGenerator cast(Type type);

  /*implicit*/ operator Attribute() const { return storage; }
  /*implicit*/ operator TypedAttr() const { return storage; }
  /*implicit*/ operator GeneratorAttr() const { return storage; }
  explicit operator bool() const { return static_cast<bool>(storage); }

  GeneratorType getType() const;
  ArrayRef<Type> getInputParamTypes() const;
  PogListAttr getMetadata() const;

  /// Returns the struct type expression. Its parameter values are inside the
  /// generator, one scope deeper than the generator itself.
  TypedAttr getBody() const;
  StructType getStructType() const;

  /// Returns true if the struct parameter at `idx` is unresolved, i.e. its
  /// value depends on an input of the generator.
  bool isUnresolvedParam(size_t idx) const;

  /// Returns true if the generator has no inputs left to bind.
  bool isFullyBound() const;

  /// Returns true if `other` is the struct type of the body, with each
  /// unresolved parameter matching any value.
  ///    Bar[?, 1] matches Bar[7, 1], Foo[1] does not match Foo[2]
  bool isEqualAllowingUnbound(Type other) const;

  /// Binds `paramValues` to the generator inputs as a `BindParamsAttr` and
  /// returns the type it forms. The type folds to the struct type when every
  /// input is bound.
  Type bindAll(ArrayRef<TypedAttr> paramValues,
               ParameterEvaluationContext *evalCtx = nullptr) const;

private:
  GeneratorAttr storage;
};

} // namespace M::KGEN::LIT

#endif // KGEN_LITDIALECT_LITATTRS_H
