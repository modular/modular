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

#include "Mojo/ToolCommon/KGENPasses.h"

#include "MemoryLocation.h"

#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/POPDialect/POPOps.h"
#include "Mojo/POPDialect/POPUtils.h"
#include "Support/MDialect/MAttrs.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/CSE.h"

using namespace M;
using namespace KGEN;
using namespace POP;

namespace M::KGEN {
#define GEN_PASS_DEF_CSE
#include "Mojo/KGENPasses.h.inc"
} // namespace M::KGEN

namespace {
class CSEPass : public impl::CSEBase<CSEPass> {
public:
  using CSEBase::CSEBase;
  void runOnOperation() override;
};

/// True if the access is volatile, has an atomic ordering, or may be
/// non-temporal. The forward reads the stored value instead of the object,
/// which keeps neither the ordering nor the hint about the cache.
bool hasOrderingOrCacheHint(Operation *op, Attribute isNonTemporal) {
  return POP::isVolatileAccess(op) || hasAtomicOrdering(op) ||
         mightBeNonTemporal(isNonTemporal);
}

/// Whether `store` wrote exactly the bytes `load` reads.
///
/// One pointer value settles it on its own: the verifier ties a pointer to
/// its pointee, so the two accesses then carry the same type over the same
/// address. Otherwise both have to resolve to one object at one offset, and
/// carry the same type, which fixes the length.
bool writesWhatIsRead(POP::StoreOp store, POP::LoadOp load,
                      const Address &loaded, TargetInfoAttr target,
                      LayoutCache &layout) {
  if (store.getArg().getType() != load.getResult().getType())
    return false;
  if (store.getPtr() == load.getPtr())
    return true;
  Address written = resolveAddress(store.getPtr(), target, layout);
  return written.sameObjectAs(loaded) && written.offset && loaded.offset &&
         *written.offset == *loaded.offset;
}

/// Replaces every `pop.load` of this function that reads back a stored value.
/// Returns how many it replaced.
///
/// The walk goes back from the load and ends at the first operation that may
/// write any byte of the object. Only the store it stops at is matched byte
/// for byte. A store of the whole value fixes what the object holds, so an
/// allocation whose address escaped earlier still qualifies. `MemoryLocation.h`
/// has the rule for two distinct objects.
unsigned forwardStoredValues(FuncOp func, TargetInfoAttr target,
                             unsigned walkBudget) {
  // Keyed on an allocation of this function, so it dies with the walk.
  EscapeCache cache;
  LayoutCache layout;
  SmallVector<std::pair<POP::LoadOp, Value>> forwarded;

  func.walk([&](POP::LoadOp load) {
    if (hasOrderingOrCacheHint(load, load.getIsNonTemporalAttr()))
      return;
    Address loaded = resolveAddress(load.getPtr(), target, layout);
    // An unresolved base is distinct from nothing, so the first operation
    // with any memory effect ends the walk. Starting it buys nothing.
    if (!loaded)
      return;

    unsigned budget = walkBudget;
    for (Operation *op = load->getPrevNode(); op && budget;
         op = op->getPrevNode()) {
      auto store = dyn_cast<POP::StoreOp>(op);
      if (store &&
          !hasOrderingOrCacheHint(store, store.getIsNonTemporalAttr()) &&
          writesWhatIsRead(store, load, loaded, target, layout)) {
        forwarded.emplace_back(load, store.getArg());
        break;
      }
      if (mayWriteObject(op, loaded, target, cache, layout, budget))
        break;
    }
  });

  // The walk reads the block it rewrites, so the rewrites are held back until
  // it finishes.
  //
  // One forwarded load can be the value another store wrote, so a value
  // recorded here may be a result the loop erases later. Each one is chased
  // through the forwards already applied before it is used.
  llvm::DenseMap<Value, Value> applied;
  for (auto [load, value] : forwarded) {
    for (auto it = applied.find(value); it != applied.end();
         it = applied.find(value))
      value = it->second;
    applied[load.getResult()] = value;
    load.getResult().replaceAllUsesWith(value);
    load.erase();
  }
  return forwarded.size();
}
} // namespace

void CSEPass::runOnOperation() {
  FuncOp func = getOperation();

  // The forward resolves an address through the data layout the target
  // carries. The elimination below needs no target, so it runs either way.
  if (TargetInfoAttr target = lookupTargetInfo(func))
    numForwarded += forwardStoredValues(func, target, walkBudget);

  // The forward removes a load, so its address computation dies and its users
  // share one value. Both are what the elimination takes.
  //
  // TODO(MOCO-5614): Make this pass self-contained. The call walks the function
  // a second time, and neither part sees what the other exposes. Upstream's
  // CSE implementation can serve as the base of one walk that does both, with
  // a scoped table of the values available in memory. Two shapes gain from it:
  //   - A store and a load through two equal address computations, such as
  //     two `pop.offset` operations with equal operands. They are distinct
  //     values until the elimination runs, so the forward declines.
  //   - A load in a block that the block of the store dominates. The walk
  //     above stays in one block.
  mlir::IRRewriter rewriter(&getContext());
  auto &domInfo = getAnalysis<mlir::DominanceInfo>();
  mlir::eliminateCommonSubExpressions(rewriter, domInfo, func);
}
