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
// This file declares common utilities shared by the parser implementation.
//
//===----------------------------------------------------------------------===//

#ifndef MOJOPARSER_MOJOUTILS_H
#define MOJOPARSER_MOJOUTILS_H

#include "Support/LLVMCompilerForwardDecls.h"
#include <cstddef>
#include <string>

namespace M::KGEN {
enum class ArgConvention : uint32_t;
class ParamDeclAttr;
class PogListAttr;
} // namespace M::KGEN

namespace M::KGEN::LIT {
class ASTDecl;
class AsyncCallOp;
class CachedOriginFinder;
class CValue;
class DefASTDecl;
class ExprNode;
class FnTypeGeneratorType;
class IREmitter;
class MojoInflightDiag;
class ParamBindings;
struct RaiseContext;
class StructDeclOp;
class StructMetaType;
class ASTType;
class OriginSetAttr;
class SharedState;
class ExprDest;
enum class SpecialFunctionKind : uint8_t;

/// Given a number, return one string if the number is 1, otherwise return the
/// other. This is typically used to generate an "s" suffix, but can also be
/// used for things like `plural(count, "was", "were")`.
inline const char *plural(size_t value, const char *one = "",
                          const char *other = "s") {
  return value == 1 ? one : other;
}

/// This function takes a list of function parameter types and returns a
/// `OriginSetAttr` consisting of the origin parameters accessible through
/// the function parameters. For example, a function with the signature
///
///   fn[lt: MutOrigin, x: WeirdReference[lt]]() -> None
///
/// May access the origin set `{mut lt}` through its parameters. This function
/// takes the param decls, which means it returns the named origin parameter
/// references accessible through the type.
///
/// This function takes a `SharedState` instance to access the cached origin
/// finder instance.
TypedAttr getOriginsAccessibleByParams(PogListAttr paramList,
                                       ArrayRef<ParamDeclAttr> params,
                                       SharedState &shared,
                                       TypedAttr captureOrigins);

/// Rewrites depth-local positional parameter references to named references,
/// using the provided declaration order.
Type replaceIndexRefsWithNamedRefs(Type type,
                                   ArrayRef<ParamDeclAttr> explicitParamDecls,
                                   ArrayRef<ParamDeclAttr> implicitOriginDecls);
Type replaceIndexRefsWithNamedRefs(Type type,
                                   ArrayRef<ParamDeclAttr> explicitParamDecls);
FunctionType
replaceIndexRefsWithNamedRefs(FunctionType functionType,
                              ArrayRef<ParamDeclAttr> explicitParamDecls,
                              ArrayRef<ParamDeclAttr> implicitOriginDecls);
FunctionType
replaceIndexRefsWithNamedRefs(FunctionType functionType,
                              ArrayRef<ParamDeclAttr> explicitParamDecls);

/// Specialize `structOp` using `bindings`; any parameter the caller left out
/// is inferred.  `declIfKnown` only points diagnostics at the declaration.
/// Returns a null type, with the diagnostic already emitted, on failure.
ASTType specializeStruct(const ParamBindings &bindings, StructDeclOp structOp,
                         ASTDecl *declIfKnown);

/// The results of calls to async functions are always bound to a `Coroutine`
/// type. This function looks up that type and binds its result type.
ASTType getBoundCoroutineType(ASTDecl &declScope, const ExprNode *expr,
                              FnTypeGeneratorType sig, TypedAttr origin);

/// Materialize an async call result into the corresponding `Coroutine[...]`
/// value.
CValue materializeAsyncCallAsCoroutine(IREmitter &emitter, AsyncCallOp call,
                                       const ExprNode *expr,
                                       FnTypeGeneratorType sig, ExprDest &dest);

/// Return the value through which a function body refers to its argument
/// `bbArg`, passed with `convention`.
CValue getFunctionArgumentValue(Value bbArg, ArgConvention convention);

/// Helper to delete code in a region and mark it as unreachable when it's
/// determined to be dead code. Raise sites in the region are removed from
/// `raiseContext`, if given, so that no handler refers to an erased raise.
void markRegionUnreachable(Region *deadRegion, Location unreachableLoc,
                           RaiseContext *raiseContext);

/// Returns true if an AnyOrigin appears anywhere in `type`.
bool typeHasAnyOrigin(SharedState &shared, Type type);

/// Check if a name is for an internal decl or not.
bool isInternalName(StringRef name);

/// Returns true if captures in `def` go through the closure storage struct.
bool usesClosurePipeline(DefASTDecl &def);

/// Return how diagnostics name `structOp`, a struct declared with `enum` or
/// `union`: "enum" or "union".
StringRef getEnumOrUnionNoun(StructDeclOp structOp);

/// Return the error for a malformed case of `structOp`, a struct declared with
/// `enum` or `union`, which names the forms a case of it takes.
StringRef getMalformedCaseMessage(StructDeclOp structOp);

/// Generate the mangled name identifying the thunk that converts a value of
/// signature `actual` into one of signature `expected`. The AST-level spelling
/// of both types keeps the name readable, and a hash of the full signatures
/// disambiguates types that share a spelling but differ in parameters.
void generateConversionThunkName(llvm::raw_ostream &os, ArrayRef<Type> keys);

} // namespace M::KGEN::LIT

#endif // MOJOPARSER_MOJOUTILS_H
