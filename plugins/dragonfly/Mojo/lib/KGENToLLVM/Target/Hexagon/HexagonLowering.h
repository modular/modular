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
//
// Declarations for the Hexagon POP->LLVM lowering contributions, shared between
// the pattern implementation and the `HexagonLowering` `TargetLowering` that
// drives it, and the getter for that `TargetLowering`.
//
//===----------------------------------------------------------------------===//

#ifndef KGEN_KGENTOLLVM_TARGET_HEXAGON_HEXAGONLOWERING_H
#define KGEN_KGENTOLLVM_TARGET_HEXAGON_HEXAGONLOWERING_H

#include "Support/ErrorOr.h"
#include "Support/MDialect/MAttrs.h"

namespace mlir {
class LLVMTypeConverter;
class RewritePatternSet;
class SymbolTable;
} // namespace mlir

namespace M::KGEN {

class TargetLowering;

/// Returns the Hexagon lowering, for the plugin to hand to the host.
const TargetLowering &getHexagonLowering();

/// Contributes the Hexagon global (module-scoped) POP->LLVM patterns: VTCM
/// placement for GPU_SHARED allocations plus libc `memalign`/`free` lowerings
/// for `pop.aligned_alloc`/`pop.aligned_free`.
ErrorOrSuccess populateHexagonLowerGlobalPOPToLLVMPatterns(
    mlir::RewritePatternSet &patterns, mlir::LLVMTypeConverter &typeConverter,
    mlir::SymbolTable &symtab, M::TargetInfoAttr targetInfo);

} // namespace M::KGEN

#endif // KGEN_KGENTOLLVM_TARGET_HEXAGON_HEXAGONLOWERING_H
