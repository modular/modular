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

#ifndef KGEN_TOOLCOMMON_IRPRINTFILTER_H
#define KGEN_TOOLCOMMON_IRPRINTFILTER_H

#include "Support/ErrorOr.h"
#include "mlir/Pass/PassManager.h"

namespace M::KGEN {

/// Reads which `--mlir-print-ir-*` options the command line carried, then
/// clears them, so that `mlir::applyPassManagerCLOptions` adds no printer of
/// its own. Without this, two instrumentations print the same dump:
/// `enableIRPrinting` appends one rather than replacing the one already
/// there.
///
/// Reports an error for an option the filtered printer cannot reproduce:
/// `--mlir-print-ir-before=`, `--mlir-print-ir-after=` and
/// `--mlir-print-ir-tree-dir=`. When `--kgen-filter-print-funcs` is not
/// given, it reads and clears nothing. Only the first call reads the options;
/// a later call changes nothing. Call it after the command line is parsed and
/// before `mlir::applyPassManagerCLOptions`.
ErrorOrSuccess readAndClearIRPrintCLOptions();

/// Adds the filtered printer to `pm`, when `readAndClearIRPrintCLOptions` found
/// a filter and a reason to print. Reports an error for
/// `--mlir-print-ir-module-scope` when the context runs with threads. Call it
/// after `mlir::applyPassManagerCLOptions`.
ErrorOrSuccess addFilteredIRPrinter(mlir::PassManager &pm);

} // namespace M::KGEN

#endif // KGEN_TOOLCOMMON_IRPRINTFILTER_H
