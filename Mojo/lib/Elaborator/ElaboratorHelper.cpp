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

#include "ElaboratorHelper.h"
#include "IREvaluatorContext.h"
#include "Mojo/Interpreter/InterpreterAttrs.h"
#include "Mojo/KGENDialect/KGENAttrs.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/Support/NameMangling.h"
#include "Mojo/ToolCommon/CompilationOptions.h"
#include "Mojo/TransformUtils/ManglingUtils.h"
#include "Support/DebugInfoDialect/IR/DebugInfoAttrs.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

using namespace M;
using namespace KGEN;

ErrorTreeOrSuccess KGEN::materializeOffloadResult(CompileOffloadOp op,
                                                  StringAttr content,
                                                  StringAttr moduleName) {
  auto *ctx = op.getContext();
  if (isa<NoneType>(op.getType()) && op.getResult().use_empty()) {
    op.erase();
    return success();
  }

  auto pointerType = PointerType::get(NoneType::get(ctx));
  auto lengthType = SIMDType::getScalarIndexType(ctx);
  auto resultType =
      StructType::get(ctx, {pointerType, lengthType, pointerType, lengthType});
  if (op.getType() != resultType) {
    std::string message;
    llvm::raw_string_ostream os(message);
    os << "invalid compile offload result type: expected " << resultType
       << ", got " << op.getType();
    return ErrorTree(op.getLoc(), std::move(message));
  }

  ImplicitLocOpBuilder b(op.getLoc(), OpBuilder(op));
  SmallVector<Value, 4> values;
  for (StringAttr bytes : {content, moduleName}) {
    // StringAttr stores a trailing NUL. Keep it in static storage but out
    // of the reported length, which includes any embedded NULs.
    StringRef data = bytes.getValue();
    StringRef terminated = data.empty()
                               ? StringRef("\0", 1)
                               : StringRef(data.data(), data.size() + 1);
    auto handle = MemoryHandleAttr::get(ctx, terminated);
    auto blob = MemoryBlobAttr::get(handle, MemoryKind::ConstGlobal, {}, {},
                                    /*addressSpace=*/0);
    auto model = MemoryModelAttr::get(MemorySpaceAttr::get(ctx, {blob}),
                                      SymbolArrayAttr::get(ctx, {}));
    values.push_back(ParamConstantOp::create(
        b, MemRefAttr::get(model, /*index=*/0, /*offset=*/0, pointerType)));
    values.push_back(
        ParamConstantOp::create(b, SIMDAttr::get(data.size(), lengthType)));
  }
  auto result = StructCreateOp::create(b, resultType, values);
  op.replaceAllUsesWith(result.getResult());
  op.erase();
  return success();
}

static void
replaceSymNames(Operation *op,
                const DenseMap<SymbolRefAttr, StringAttr> &symToRename) {
  if (symToRename.empty())
    return;

  mlir::AttrTypeReplacer replacer;
  replacer.addReplacement([&](FuncSymbolAttr attr) {
    auto iter = symToRename.find(attr.getSymbol());
    if (iter != symToRename.end())
      return FuncSymbolAttr::get(iter->second, attr.getType(),
                                 attr.getParamValues());
    return attr;
  });

  replacer.recursivelyReplaceElementsIn(op, /*replaceAttrs=*/true,
                                        /*replaceLocs=*/true,
                                        /*replaceTypes=*/true);
}

/// Apply the linkage name formula.
///
/// This function is called from two places that must produce identical names:
///
///   1. renameFunctions (post-elaboration, both host & offload side): renames
///      the concrete FuncOps in the elaborated module to their final symbols.
///
///   2. evaluateMangledName (during parameter evaluation, host side): computes
///      the name that get_linkage_name will return. This is typically used so
///      the host runtime knows what kernel entry point symbol to dispatch to.
///
/// Centralizing the formula here ensures the kernel entry point symbol written
/// into the binary and the name the host looks up are always identical.
StringAttr KGEN::applyLinkageName(StringAttr resolved, LinkageNameAttr lna,
                                  bool sanitize, StringRef symName,
                                  mlir::FunctionType funcType) {
  bool mangle = lna.getMangle().getValue();
  // First sanitize the linkage name if asked. If we're mangling the name, keep
  // all characters. Else, produce a short mangled name of 32 characters.
  // FIXME: Perhaps split apart the concepts of sanitization and name
  // shortening, and stop conflating it to exclusively offload targets.
  if (sanitize) {
    size_t charToKeep = !mangle ? 32 : std::numeric_limits<size_t>::max();
    resolved = sanitizeSymbolToUnderscores(resolved, charToKeep);
  }

  // If we're not mangling, we're done
  if (!mangle)
    return resolved;
  // Else append a unique suffix derived from the symName and the printed
  // function type. This matches the symbol produced by the offload rename loop
  // (renameFunctions) and the name looked up by the host (get_linkage_name /
  // evaluateMangledName).
  std::string funcTypeStr;
  llvm::raw_string_ostream os(funcTypeStr);
  funcType.print(os);
  return appendAutoMangledSuffix(resolved, symName, funcTypeStr);
}

bool KGEN::sanitizesSymbolNames(TargetInfoAttr target) {
  return target.isGPU() || isGPUTriple(target.getTriple());
}

void KGEN::renameFunctions(mlir::ModuleOp theModule, bool isGPU, bool &failed) {
  DenseMap<SymbolRefAttr, StringAttr> symToRename;
  DenseMap<StringAttr, FuncOp> renamedTo;

  for (FuncOp func : theModule.getOps<FuncOp>()) {
    StringAttr newName;

    if (auto linkageNameAttr = func.getLinkageNameAttr()) {
      auto prefixAttr = dyn_cast<StringAttr>(linkageNameAttr.getName());
      if (!prefixAttr) {
        failed = true;
        mlir::emitError(func.getLoc())
            << "unable to resolve `linkageName` '" << linkageNameAttr.getName()
            << "' to a string before renaming";
        func.removeLinkageNameAttr();
        continue;
      }
      StringRef prefix = prefixAttr.getValue();
      StringAttr userName = StringAttr::get(theModule.getContext(), prefix);
      newName = applyLinkageName(userName, linkageNameAttr, /*sanitize=*/isGPU,
                                 func.getSymName(), func.getFunctionType());
      func.removeLinkageNameAttr();
    }

    // When a linkage name is set, newName is already set above.
    // When a linkage name is absent, sanitize the auto-mangled sym_name as
    // before.
    if (isGPU && !newName)
      newName = sanitizeSymbolToAlnum(func.getSymNameAttr());

    if (!newName || newName == func.getSymNameAttr())
      continue;

    auto [it, inserted] = renamedTo.try_emplace(newName, func);
    if (!inserted) {
      failed = true;
      mlir::emitError(func.getLoc()) << "duplicate functions named " << newName;
      mlir::emitRemark(it->second.getLoc()) << "existing function here";
      continue;
    }
    StringAttr oldSym = func.getSymNameAttr();
    symToRename[FlatSymbolRefAttr::get(oldSym)] = newName;
    func.setSymName(newName);
    DebugInfo::updateSubprogram(func, newName);
  }

  replaceSymNames(theModule, symToRename);
}

std::string KGEN::makeOffloadGroupKey(CompileOffloadOp op) {
  std::string key;
  llvm::raw_string_ostream os(key);
  // Separated, so that ("ab", "") and ("a", "b") do not collide.
  os << cast<StringAttr>(op.getEmissionOptionAttr()).getValue() << ';'
     << cast<StringAttr>(op.getEmissionLinkOptionAttr()).getValue();
  // An empty dictionary means what absent means, so it must key the same.
  if (DictionaryAttr targetAttrs = op.getTargetAttrsAttr();
      targetAttrs && !targetAttrs.empty())
    os << ';' << targetAttrs;
  return key;
}

ErrorTreeOrSuccess KGEN::sortAndBundleOffloadOps(
    const llvm::SetVector<CompileOffloadOp> &offloadOps,
    mlir::SymbolTable &symTab,
    llvm::function_ref<ErrorTreeOrSuccess(CompileOffloadOp, StringAttr)>
        bundleOp) {
  struct BundleItem {
    StringAttr name;
    CompileOffloadOp op;
  };
  SmallVector<BundleItem> items;
  items.reserve(offloadOps.size());
  for (CompileOffloadOp op : offloadOps) {
    ErrorTreeOr<OffloadFunc> offloadFuncOr = extractOffloadFunc(op, symTab);
    if (offloadFuncOr.isError())
      return offloadFuncOr.takeError();
    auto [symbol, func] = offloadFuncOr.takeValue();

    // Bundle by the auto-mangled name rather than the `@__name` linkage name,
    // which several instantiations may share.
    StringAttr name = StringAttr::get(
        op.getContext(), mangleParameterValues(func, symbol.getParamValues()));
    items.push_back({name, op});
  }

  // The same kernel can be offloaded more than once (e.g. for different targets
  // or emission kinds), so tie-break equal names on the target and emission
  // attributes. The separators keep the key legible if it is ever dumped while
  // debugging a bundling-order question.
  auto emissionKey = [](CompileOffloadOp op) {
    std::string key;
    llvm::raw_string_ostream os(key);
    os << op.getTargetTypeAttr() << ';' << op.getEmissionKindAttr() << ';'
       << op.getEmissionOptionAttr() << ';' << op.getEmissionLinkOptionAttr();
    // Keyed the same way as makeOffloadGroupKey: an empty dictionary means
    // what absent means, so the two must not disagree.
    if (DictionaryAttr targetAttrs = op.getTargetAttrsAttr();
        targetAttrs && !targetAttrs.empty())
      os << ';' << targetAttrs;
    return key;
  };
  llvm::sort(items, [&](const BundleItem &lhs, const BundleItem &rhs) {
    if (lhs.name != rhs.name)
      return lhs.name.getValue() < rhs.name.getValue();
    return emissionKey(lhs.op) < emissionKey(rhs.op);
  });

  for (const BundleItem &item : items) {
    ErrorTreeOrSuccess result = bundleOp(item.op, item.name);
    if (result.isError())
      return result.takeError();
  }

  return success();
}

int64_t M::KGEN::countOps(Region &region) {
  int64_t count = 0;
  region.walk([&](Operation *) { ++count; });
  return count;
}
