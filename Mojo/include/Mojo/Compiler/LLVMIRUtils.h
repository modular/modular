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

#ifndef KGEN_OBJECTCOMPILER_LLVMIRUTILS_H
#define KGEN_OBJECTCOMPILER_LLVMIRUTILS_H

#include "Support/ErrorOr.h"
#include "Support/LLVMForwardDecls.h"
#include "llvm/ADT/FunctionExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/IR/Module.h"

namespace M::KGEN {

//===----------------------------------------------------------------------===//
// LLVMModuleAndContext
//===----------------------------------------------------------------------===//

/// A pair of an LLVM module and the LLVM context that holds ownership of the
/// objects. This is a useful class for parallelizing LLVM and managing
/// ownership of LLVM instances.
class LLVMModuleAndContext {
public:
  /// Expose the underlying LLVM context to create the module. This is the only
  /// way to access the LLVM context to prevent accidental sharing.
  ErrorOrSuccess create(
      function_ref<ErrorOr<std::unique_ptr<llvm::Module>>(llvm::LLVMContext &)>
          createModule);

  llvm::Module &operator*() { return *module; }
  llvm::Module *operator->() { return module.get(); }

  /// False until `create` succeeds.
  bool hasModule() const { return module != nullptr; }

  void reset();

private:
  /// LLVM context stored in a unique pointer so that we can move this type.
  std::unique_ptr<llvm::LLVMContext> ctx =
      std::make_unique<llvm::LLVMContext>();
  /// The paired LLVM module.
  std::unique_ptr<llvm::Module> module;
};

//===----------------------------------------------------------------------===//
// Module Splitter
//===----------------------------------------------------------------------===//

using LLVMSplitProcessFn =
    function_ref<void(llvm::unique_function<LLVMModuleAndContext()>,
                      std::optional<int64_t>, unsigned)>;

/// Passes the parts that `splitPerFunction` held back to `processFn`, without
/// the functions in `dropFns`.
using LLVMHeldParts = llvm::unique_function<void(
    const llvm::StringSet<> &dropFns, LLVMSplitProcessFn processFn)>;

/// Returns the names of the functions that `module` defines.
llvm::SmallVector<llvm::StringRef>
getDefinedFunctions(const llvm::Module &module);

/// Helper to create a lambda that just forwards a preexisting modu.e.
inline llvm::unique_function<LLVMModuleAndContext()>
forwardModule(LLVMModuleAndContext &&module) {
  return [module = std::move(module)]() mutable { return std::move(module); };
}

/// support for splitting an LLVM module into multiple parts using exported
/// functions as anchors, and pull in all dependency on the call stack into one
/// module.
///
/// With `outlineSharedSubtrees`, a subtree reached from many anchors is
/// emitted into its own module instead of cloned into each. Promoted linkage
/// is recorded in `symbolLinkageTypes` for `MCLinker` to restore. Accelerator
/// callers pass false: a kernel module must be self-contained to be
/// loadable.
///
/// When the module splits, `recordSharedFunctions` gets the number of parts.
/// It also maps each function that more than one part defines to those parts,
/// in increasing order. It runs before the first `processFn` call.
void splitPerExported(
    LLVMModuleAndContext module, LLVMSplitProcessFn processFn,
    llvm::StringMap<llvm::GlobalValue::LinkageTypes> &symbolLinkageTypes,
    bool outlineSharedSubtrees = false, unsigned threads = 2,
    llvm::function_ref<void(size_t,
                            llvm::StringMap<llvm::SmallVector<unsigned>>)>
        recordSharedFunctions = nullptr);

/// support for splitting an LLVM module into multiple parts with each part
/// contains only one function (with exception for coroutine related functions.)
///
/// The parts that define a function in `holdFns` go to `heldParts` instead of
/// `processFn`. `*heldParts` must be empty on entry. The caller calls
/// `heldParts` once it knows which of those functions to drop. A held part
/// reserves function numbers for all its functions, dropped ones included.
void splitPerFunction(
    LLVMModuleAndContext module, LLVMSplitProcessFn processFn,
    llvm::StringMap<llvm::GlobalValue::LinkageTypes> &symbolLinkageTypes,
    int64_t inputModuleIdx = 0, unsigned numFunctionBase = 0,
    const llvm::StringSet<> *holdFns = nullptr,
    LLVMHeldParts *heldParts = nullptr);

} // namespace M::KGEN

#endif // KGEN_OBJECTCOMPILER_LLVMIRUTILS_H
