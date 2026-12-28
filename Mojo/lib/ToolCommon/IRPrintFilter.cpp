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

#include "Mojo/ToolCommon/IRPrintFilter.h"
#include "Mojo/ToolCommon/KGENPassCLOptions.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Regex.h"
#include <mutex>
#include <optional>
#include <string>
#include <utility>

using namespace M;
using namespace KGEN;

namespace {

/// Which `--mlir-print-ir-*` options the command line carried, read before
/// they were cleared.
struct PrintRequest {
  bool taken = false;
  bool before = false;
  bool after = false;
  bool afterOnlyOnChange = false;
  bool afterOnlyOnFailure = false;
  bool moduleScope = false;
  llvm::Regex filter;
};

PrintRequest &request() {
  static PrintRequest state;
  return state;
}

/// One lock for every printer. Each pass manager builds its own config, and
/// `PerThreadPassManagers` builds one per thread, but they all write to the
/// same stream.
std::mutex &printMutex() {
  static std::mutex mutex;
  return mutex;
}

/// The upstream option of this name, or null when MLIR has not registered it.
llvm::cl::Option *findOption(llvm::StringRef name) {
  auto &options = llvm::cl::getRegisteredOptions();
  auto it = options.find(name);
  return it == options.end() ? nullptr : it->second;
}

/// True when the command line carried the option. The value itself needs the
/// option's concrete type, which `PassManagerOptions.cpp` keeps private; every
/// option read here defaults to off, so an occurrence means on. An explicit
/// `=false` therefore reads as on.
bool wasGiven(llvm::StringRef name) {
  llvm::cl::Option *option = findOption(name);
  return option && option->getNumOccurrences() > 0;
}

void clearOption(llvm::StringRef name) {
  if (llvm::cl::Option *option = findOption(name))
    option->reset();
}

using FingerPrints =
    llvm::SmallVector<std::pair<mlir::Operation *, mlir::OperationFingerPrint>,
                      4>;

/// Prints only the symbols that match the filter. The config cannot change
/// what the instrumentation's callback prints, because the banner and the
/// `print` of the anchor op both sit inside that callback, so this one writes
/// its own output and discards the callback.
///
/// TODO: Move the symbol filter into MLIR's IR printer, as LLVM has
/// `-filter-print-funcs`. Until then, the filter does not support the
/// per-pass options `--mlir-print-ir-before=` and `--mlir-print-ir-after=`.
class FilteredIRPrinterConfig : public mlir::PassManager::IRPrinterConfig {
public:
  FilteredIRPrinterConfig(const PrintRequest &request, llvm::raw_ostream &out)
      : IRPrinterConfig(/*printModuleScope=*/false, request.afterOnlyOnChange,
                        request.afterOnlyOnFailure),
        request(request), out(out) {}

  void printBeforeIfEnabled(mlir::Pass *pass, mlir::Operation *op,
                            PrintCallbackFn) override;
  void printAfterIfEnabled(mlir::Pass *pass, mlir::Operation *op,
                           PrintCallbackFn) override;

private:
  llvm::SmallVector<mlir::Operation *, 4> findMatches(mlir::Operation *op);
  void print(llvm::StringRef when, mlir::Pass *pass,
             llvm::ArrayRef<mlir::Operation *> matches);

  const PrintRequest &request;
  llvm::raw_ostream &out;

  /// For `--mlir-print-ir-after-change`, the fingerprint of each match before
  /// the pass. A pass instance runs on one op at a time, but the pass manager
  /// shares this config between the threads that run its clones.
  std::mutex fingerPrintsMutex;
  llvm::DenseMap<mlir::Pass *, FingerPrints> fingerPrints;
};

void FilteredIRPrinterConfig::printBeforeIfEnabled(mlir::Pass *pass,
                                                   mlir::Operation *op,
                                                   PrintCallbackFn) {
  if (!request.before && !request.afterOnlyOnChange)
    return;
  llvm::SmallVector<mlir::Operation *, 4> matches = findMatches(op);
  if (request.afterOnlyOnChange) {
    FingerPrints before;
    for (mlir::Operation *match : matches)
      before.emplace_back(match, mlir::OperationFingerPrint(match));
    std::lock_guard<std::mutex> lock(fingerPrintsMutex);
    fingerPrints.insert_or_assign(pass, std::move(before));
  }
  if (request.before)
    print("Before", pass, matches);
}

void FilteredIRPrinterConfig::printAfterIfEnabled(mlir::Pass *pass,
                                                  mlir::Operation *op,
                                                  PrintCallbackFn) {
  if (!request.after)
    return;
  llvm::SmallVector<mlir::Operation *, 4> matches = findMatches(op);
  if (request.afterOnlyOnChange) {
    FingerPrints before;
    {
      std::lock_guard<std::mutex> lock(fingerPrintsMutex);
      auto it = fingerPrints.find(pass);
      if (it != fingerPrints.end()) {
        before = std::move(it->second);
        fingerPrints.erase(it);
      }
    }
    // The instrumentation calls this only when the anchor op changed; print
    // only the matches inside it that changed too.
    llvm::erase_if(matches, [&](mlir::Operation *match) {
      auto it = llvm::find_if(
          before, [&](const auto &entry) { return entry.first == match; });
      return it != before.end() &&
             it->second == mlir::OperationFingerPrint(match);
    });
  }
  print("After", pass, matches);
}

llvm::SmallVector<mlir::Operation *, 4>
FilteredIRPrinterConfig::findMatches(mlir::Operation *op) {
  mlir::Operation *root = op;
  if (request.moduleScope) {
    while (mlir::Operation *parent = root->getParentOp())
      root = parent;
  }

  llvm::SmallVector<mlir::Operation *, 4> matches;
  root->walk<mlir::WalkOrder::PreOrder>(
      [&](mlir::Operation *nested) -> mlir::WalkResult {
        auto name = nested->getAttrOfType<mlir::StringAttr>(
            mlir::SymbolTable::getSymbolAttrName());
        if (!name || !request.filter.match(name.getValue()))
          return mlir::WalkResult::advance();
        matches.push_back(nested);
        // The dump of a match already holds every symbol nested in it.
        return mlir::WalkResult::skip();
      });
  return matches;
}

void FilteredIRPrinterConfig::print(llvm::StringRef when, mlir::Pass *pass,
                                    llvm::ArrayRef<mlir::Operation *> matches) {
  if (matches.empty())
    return;

  std::lock_guard<std::mutex> lock(printMutex());
  for (mlir::Operation *match : matches) {
    auto name = match->getAttrOfType<mlir::StringAttr>(
        mlir::SymbolTable::getSymbolAttrName());
    out << "// -----// IR Dump " << when << " " << pass->getName();
    // Under `--mlir-print-ir-after-failure`, the instrumentation prints after a
    // pass only when it failed.
    if (when == "After" && request.afterOnlyOnFailure)
      out << " Failed";
    out << ": ";
    pass->printAsTextualPipeline(out);
    out << " ('" << match->getName() << "' operation: @" << name.getValue()
        << ") //----- //\n";
    mlir::OpPrintingFlags flags = getOpPrintingFlags();
    match->print(out, match->getBlock() ? flags.useLocalScope() : flags);
    out << "\n\n";
  }
}

} // namespace

ErrorOrSuccess KGEN::readAndClearIRPrintCLOptions() {
  PrintRequest &state = request();
  // A production build compiles the option out, so the filter is never on.
  std::optional<std::string> filter = KGENPassCLOptions::filterPrintFuncs();
  if (!filter || filter->empty() || state.taken)
    return {};

  for (llvm::StringRef unsupported :
       {"mlir-print-ir-before", "mlir-print-ir-after",
        "mlir-print-ir-tree-dir"}) {
    if (wasGiven(unsupported)) {
      return Error("--kgen-filter-print-funcs does not work with --" +
                   unsupported.str() +
                   "; use --mlir-print-ir-before-all or "
                   "--mlir-print-ir-after-all");
    }
  }

  state.before = wasGiven("mlir-print-ir-before-all");
  state.after = wasGiven("mlir-print-ir-after-all") ||
                wasGiven("mlir-print-ir-after-failure");
  if (!state.before && !state.after)
    return {};

  // Like MLIR, `-after-change` only qualifies an after-print.
  state.afterOnlyOnChange =
      state.after && wasGiven("mlir-print-ir-after-change");
  state.afterOnlyOnFailure = wasGiven("mlir-print-ir-after-failure");
  state.moduleScope = wasGiven("mlir-print-ir-module-scope");

  std::string error;
  state.filter = llvm::Regex(*filter);
  if (!state.filter.isValid(error))
    return Error("--kgen-filter-print-funcs is not a regex: " + error);

  for (llvm::StringRef taken :
       {"mlir-print-ir-before-all", "mlir-print-ir-after-all",
        "mlir-print-ir-after-change", "mlir-print-ir-after-failure",
        "mlir-print-ir-module-scope"})
    clearOption(taken);

  state.taken = true;
  return {};
}

ErrorOrSuccess KGEN::addFilteredIRPrinter(mlir::PassManager &pm) {
  const PrintRequest &state = request();
  if (!state.taken)
    return {};
  if (state.moduleScope && pm.getContext()->isMultithreadingEnabled())
    return Error("--mlir-print-ir-module-scope needs --mlir-disable-threading");
  pm.enableIRPrinting(
      std::make_unique<FilteredIRPrinterConfig>(state, llvm::errs()));
  return {};
}
