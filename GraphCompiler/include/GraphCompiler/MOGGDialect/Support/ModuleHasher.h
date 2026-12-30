//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the MAX License:
// https://modular.com/legal/max-license
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//

#ifndef GENERICML_GRAPHCOMPILER_MOGGDIALECT_SUPPORT_MODULEHASHER_H
#define GENERICML_GRAPHCOMPILER_MOGGDIALECT_SUPPORT_MODULEHASHER_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/MapVector.h"

namespace M::KGEN {
class GeneratorOp;
}

namespace M::MOGG {

/// Computes the semantic hash of each operation in `module`.
///
/// `symtab` must be the table for `module`, and no top-level symbol may be
/// added, erased or renamed between its construction and this call: the hash
/// is taken through it, so a table that disagrees with the module changes the
/// hashed bytes. A cached `mlir::SymbolTableAnalysis` does not satisfy this on
/// its own, because it reports itself as never invalidated, so a pass that
/// mutates symbols leaves it stale.
void hashModuleContents(mlir::ModuleOp module, const mlir::SymbolTable &symtab);

/// Computes the semantic hash for each operation in the given module and then
/// renames the `symbolsToRename` operations based on their semantic hash.
///
/// `symtab` carries the same precondition as `hashModuleContents`. The result
/// iterates in `symbolsToRename` order, so callers that serialize it stay
/// deterministic.
llvm::MapVector<mlir::StringAttr, KGEN::GeneratorOp> applySemanticNaming(
    mlir::ModuleOp module, llvm::ArrayRef<mlir::StringAttr> symbolsToRename,
    const mlir::SymbolTable &symtab, llvm::StringRef namePrefix = "");

} // namespace M::MOGG

#endif // GENERICML_GRAPHCOMPILER_MOGGDIALECT_SUPPORT_MODULEHASHER_H
