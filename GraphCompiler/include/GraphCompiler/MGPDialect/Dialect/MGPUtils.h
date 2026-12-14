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
// Compile-time utilities for working with MGP buffers operands and operations.
//
//===----------------------------------------------------------------------===//

#ifndef GENERICML_MGPDIALECT_MGPUTILS_H
#define GENERICML_MGPDIALECT_MGPUTILS_H

#include "GraphCompiler/MGPDialect/Dialect/MGPTypes.h"
#include "Support/LLVMCompilerForwardDecls.h"
#include "mlir/IR/Operation.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"

namespace M::MGP {

/// Lower a dimension to an mlir index.
Value dimensionToIndex(OpBuilder &builder, Location loc, Value dim);
Value indexToDimension(OpBuilder &builder, Location loc, Value index);

/// Returns the !mgp.context in use in block, from:
///  - a block argument (e.g. the second 'execute' argument, or a control flow
///    sub-block argument).
///  - an mgp.context.create in the block (e.g. in 'init').
///  - the parent block, for a sub-block that didn't carry the !mgp.context
///    down. Using it there is illegal until fixupIsolatedFromAbove repairs
///    the model.
TypedValue<MGP::ContextType> getContextForBlock(Block *block);

/// Record the given op has the given in/out semantics.
///
/// Only to be used for ops without an ODS definition. All others should
/// implement the MGPInOutSemanticsOpInterface interface.
void setInOutSignature(Operation *op, InOutSignatureAttr inOutSig);

/// Returns the in/out semantics for operand.
InOutSignatureAttr::InOutSemantics getInOutSemantics(OpOperand &opOperand);

/// Returns true if operand is mutated by its op (ie it has either an 'out'
/// or an 'in/out' semantics).
bool isMutated(OpOperand &opOperand);

/// The device a tensor/buffer graph input lives on. Both types default their
/// `#M.device_ref` parameter to the host, so an omitted device reads as CPU.
DeviceRefAttr graphInputDevice(Value v);

/// A plan from `planBuffers`: one offset per allocation, and the bytes the
/// pool needs.
struct BufferPlan {
  int64_t highWatermark = 0;
  SmallVector<int64_t> offsets;
};

/// Places allocations by greedy best fit, in allocation order: each allocation
/// takes the smallest existing block that fits and whose members can all share
/// with it, or else a new block at the end of the pool. `canShare` is the
/// row-major `n * n` sharing matrix. Places allocations like `BufferPlanState`
/// in `buffer_plan.mojo`, which plans the allocations whose sizes are known
/// only at runtime.
BufferPlan planBuffers(ArrayRef<int64_t> sizes, ArrayRef<int64_t> alignments,
                       const llvm::SmallBitVector &canShare);

} // namespace M::MGP

#endif // GENERICML_MGPDIALECT_MGPUTILS_H
