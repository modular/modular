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

#ifndef KGEN_TRANSFORMUTILS_SLICINGUTILS_H
#define KGEN_TRANSFORMUTILS_SLICINGUTILS_H

#include "AsyncRT/Runtime/AsyncValueRef.h"
#include "Mojo/KGENDialect/KGENUtils.h"
#include "Mojo/TransformUtils/SplitPlanner.h"
#include "Support/LLVMCompilerForwardDecls.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "llvm/ADT/FunctionExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include <memory>
#include <vector>

namespace mlir::LLVM {
class GlobalOp;
} // namespace mlir::LLVM

namespace M {
/// Slice the dependencies of an operation out of the existing module into the
/// self-contained slice module.
void sliceDependencies(Operation *op, SymbolTable &sliceSymtab,
                       const SymbolTable &symtab, IRMapping &reusedMapping,
                       DenseSet<const void *> &visited);

/// Produce a standalone MLIR module by slicing out the dependencies of the
/// provided exported ops.
OwningOpRef<ModuleOp>
produceStandaloneModule(const SymbolTable &symtab,
                        const KGEN::ExportMap &exportedSymbols,
                        bool overrideExported = false);

/// Produce a standalone MLIR module by slicing out the dependencies of the
/// provided exported ops. An `IRMapping` can be provided to be able to map
/// into the sliced module.
OwningOpRef<ModuleOp>
produceStandaloneModule(const SymbolTable &symtab,
                        const KGEN::ExportMap &exportedSymbols,
                        IRMapping &mapping, bool overrideExported = false);

/// Splits a module in the LLVM dialect into one module per exported function,
/// so that each slice translates to LLVM IR in its own LLVM context and on its
/// own thread.
///
/// The partition is `planSplitPerExported`, which `KGEN::splitPerExported`
/// also uses on LLVM IR. A slice is the transitive closure of one exported
/// symbol, and the users of a mutable global or of another exported symbol
/// share a slice.
///
/// `produceStandaloneModule` clones one closure for each call. This class
/// walks the module once for all slices, and clones only the symbols that
/// more than one slice holds.
class LLVMDialectModuleSplitter {
public:
  explicit LLVMDialectModuleSplitter(OwningOpRef<ModuleOp> module)
      : module(std::move(module)) {}

  /// Computes the partition. Fails with a diagnostic when the module holds an
  /// alias, an ifunc, a comdat or a module-level op that names a symbol. It
  /// also fails when an LLVM dialect op names a symbol that the module does not
  /// define. A failure leaves the module unchanged. A symbol reference in
  /// a discardable attribute or in an op of another dialect may name something
  /// outside the module, so the partition ignores it when it does not resolve.
  ///
  /// `isSliceLocalGlobal` names the globals that each slice can hold its own
  /// copy of, such as one in the shared memory of a GPU block. Such a global
  /// neither roots a slice nor ties its users together.
  ///
  /// A nonzero `outlineThreads` lets an internal function that several
  /// exported symbols reach get a slice of its own, by the rule of
  /// `planSplitPerExported`. Its linkage becomes weak_odr, and the slices that
  /// call it declare it.
  /// Such slices are not self-contained, so only a target that links them
  /// back into one object can use this.
  LogicalResult
  plan(function_ref<bool(mlir::LLVM::GlobalOp)> isSliceLocalGlobal,
       unsigned outlineThreads = 0);

  size_t getNumSlices() const { return slices.size(); }
  size_t getNumSymbols(size_t idx) const { return slices[idx].members.size(); }

  /// The internal functions that `plan` gave a slice of their own.
  ArrayRef<StringAttr> getOutlinedFunctions() const {
    return outlinedFunctions;
  }

  /// The functions that more than one slice clones, each with the linkage it
  /// had before `plan` made the clones linkonce_odr. `MCLinker` restores that
  /// linkage in the emitted definition. Call after `plan`.
  ArrayRef<std::pair<StringAttr, mlir::LLVM::Linkage>>
  getSharedClonedLinkages() const {
    return sharedClonedLinkages;
  }

  /// Maps each function that more than one slice defines to the slices that
  /// define it, in increasing order. Call after `plan`.
  llvm::StringMap<llvm::SmallVector<unsigned>> getSharedFunctions() const;

  /// Returns slice `idx`. Call once per slice. Calls for different slices may
  /// run on different threads.
  OwningOpRef<ModuleOp> takeSlice(size_t idx);

private:
  struct Slice {
    OwningOpRef<ModuleOp> module;
    /// Indices into `symbols`, in module order.
    std::vector<unsigned> members;
    /// The symbols that members reference but the slice does not hold, in
    /// module order.
    std::vector<unsigned> declared;
  };

  LogicalResult collectSymbols();
  LogicalResult collectDependencies(bool countInstructions);
  void
  classifySymbols(function_ref<bool(mlir::LLVM::GlobalOp)> isSliceLocalGlobal);

  OwningOpRef<ModuleOp> module;

  /// The functions and globals of the module, in module order.
  std::vector<Operation *> symbols;
  DenseMap<StringAttr, unsigned> symbolIndex;
  /// What `planSplitPerExported` reads of each symbol.
  std::vector<SplitSymbol> splitSymbols;
  /// Module-level ops that are not symbols. Every slice gets a copy.
  SmallVector<Operation *> moduleOps;

  SmallVector<StringAttr> outlinedFunctions;

  /// Each function that several slices clone, with its original linkage.
  SmallVector<std::pair<StringAttr, mlir::LLVM::Linkage>> sharedClonedLinkages;

  /// The number of slices that hold each symbol. A symbol in one slice moves
  /// there; a symbol in several stays in the module and each slice clones it.
  std::vector<unsigned> numSlicesUsing;
  std::vector<Slice> slices;

  /// One declaration of each symbol in a `Slice::declared`, for the slices to
  /// clone. The definition may already be in another slice's module.
  OwningOpRef<ModuleOp> declarations;
  DenseMap<unsigned, Operation *> declarationOf;
};

/// Picks the slice that emits each function shared by several slices of a
/// split. The copies can differ after optimization. The inliner prefers to
/// inline a callee into its only caller, and each slice holds a different set
/// of callers. Emitting the copy from whichever slice finishes first would tie
/// the output to thread timing.
///
/// To keep the output deterministic, the shared function is emitted by the
/// highest-numbered slice that still defines it after optimization. That
/// choice depends only on the split, which is fixed for a given thread count.
/// Optimization can delete a slice's copy. So a slice decides whether to emit
/// the function only after every higher-numbered slice that defines it has
/// finished optimizing. The split sorts slices largest first, so the slices
/// being waited on are smaller and usually finish early.
///
/// `afterHigherSlicesRecord` needs an instance made by `std::make_shared`.
class SharedFunctionOwners
    : public std::enable_shared_from_this<SharedFunctionOwners> {
public:
  /// `holders` maps each function that several slices define before
  /// optimization to those slices, in increasing order.
  SharedFunctionOwners(AsyncRT::CPUDevice &cpuDevice, size_t numSlices,
                       llvm::StringMap<llvm::SmallVector<unsigned>> holders);

  /// Records the shared functions that slice `idx` defines after optimization.
  /// Each slice calls this once, and passes no functions on an error.
  void record(size_t idx, ArrayRef<StringRef> definedFns);

  /// Returns the functions of `definedFns` that a slice higher than `idx`
  /// defines before optimization.
  llvm::StringSet<>
  getSharedWithHigherSlices(size_t idx, ArrayRef<StringRef> definedFns) const;

  /// Calls `fn` once the slices higher than `idx` that define a function in
  /// `fns` have called `record`. `fn` gets the functions of `fns` that one of
  /// those slices still defines after optimization. Slice `idx` drops them.
  void afterHigherSlicesRecord(
      size_t idx, llvm::StringSet<> fns,
      llvm::unique_function<void(const llvm::StringSet<> &dropFns)> fn);

private:
  /// Returns the holders of `fn` above slice `idx`.
  ArrayRef<unsigned> getHoldersAbove(StringRef fn, size_t idx) const;

  llvm::StringMap<llvm::SmallVector<unsigned>> holders;

  /// What each slice records.
  SmallVector<AsyncRT::AsyncValueRef<llvm::StringSet<>>> defined;
};
} // namespace M

#endif // KGEN_TRANSFORMUTILS_SLICINGUTILS_H
