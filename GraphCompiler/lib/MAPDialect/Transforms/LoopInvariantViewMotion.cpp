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
// Hoists chains of index-transform ops (ops implementing
// MAP::IndexTransformOpInterface, e.g. map.index.slice) out of any
// CapturingFusionClosure (map.iter.elementwise.body, map.iter.prologue,
// map.iter.epilogue) into a chain of "stride" ops (e.g.
// map.index.slice.stride) in the enclosing map.iter.opaque, so the transform
// runs once per kernel invocation instead of once per loop index.
//
//===----------------------------------------------------------------------===//

#include "GraphCompiler/MAPDialect/Dialect/MAPOps.h"
#include "GraphCompiler/MAPDialect/Transforms/MAPTransforms.h"
#include "GraphCompiler/MODialect/MOTypes.h"
#include "GraphCompiler/Support/DataflowUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"

using namespace M;
using namespace mlir;

namespace M::MAP {

#define GEN_PASS_DEF_LOOPINVARIANTVIEWMOTION
#include "GraphCompiler/MAPDialect/Transforms/MAPTransforms.h.inc"

namespace {

// Walks backward from `index` through a chain of index-transform ops,
// closest-to-load first, stopping at the first value that isn't one
// (typically the closure's own index block argument).
SmallVector<IndexTransformOpInterface> collectIndexTransformChain(Value index) {
  SmallVector<IndexTransformOpInterface> chain;
  Value current = index;
  while (Operation *def = current.getDefiningOp()) {
    auto transform = dyn_cast<IndexTransformOpInterface>(def);
    if (!transform)
      break;
    chain.push_back(transform);
    current = transform.getIndex();
  }
  return chain;
}

// Whether `op`'s result reaches a `map.store` index or a concat select's
// index, directly or through further index transforms. Such an op maps an
// INDEX, not a tensor, so it cannot become a `.stride` view and stays in the
// closure. A load-side view composed on such a transform still hoists (e.g. a
// broadcast on a reshaped store index hoists; the reshape stays). The walk
// stays in index space, so a store consuming a loaded VALUE does not count.
bool transitivelyFeedsIndex(IndexTransformOpInterface op) {
  return walkDataflowGraph<WalkDirection::Consumers>(
             op.getOperation(),
             [](Operation *user) -> WalkResult {
               if (isa<StoreOp, ConcatSelectOp>(user))
                 return WalkResult::interrupt();
               if (isa<IndexTransformOpInterface>(user))
                 return WalkResult::advance();
               return WalkResult::skip();
             })
      .wasInterrupted();
}

// Whether `op` lowers to MOGG inside the closure, so it can stay there.
bool lowersInClosure(IndexTransformOpInterface op) {
  return isa<LowerableToMOGGInterface>(*op);
}

// Whether `op`'s strided view would read a source that isn't contiguous: it
// needs one, and a view hoisted before it (`hoisted`) isn't.
bool readsNonContiguousSource(IndexTransformOpInterface op,
                              ArrayRef<IndexTransformOpInterface> hoisted) {
  return op.requiresContiguousSource() &&
         !llvm::all_of(hoisted, [](IndexTransformOpInterface view) {
           return view.requiresContiguousSource();
         });
}

// Length of the leading run of `chain` that hoists into views. Feeding an
// index is monotonic toward the loop index, so the run stops at the first op
// that does. It also stops at an op whose view needs a contiguous source over
// a view that isn't one, such as a reshape over a broadcast. That op and the
// ops below it, toward the loop index, stay in the closure, which works when
// they all lower there:
//
//   load %t[broadcast(reshape(%i))]  =>  %v = broadcast.stride(%t)
//                                        load %v[reshape(%i)]
//
// TODO(GEX-3346): when an op below it can't lower in the closure (a slice under
// the reshape), the reshape still hoists over the non-contiguous view and
// reads the wrong elements. Fix it when such a chain shows up: materialize the
// view, or lower the other index ops in the closure.
size_t hoistablePrefixLen(ArrayRef<IndexTransformOpInterface> chain) {
  size_t n = 0;
  while (n < chain.size() && !transitivelyFeedsIndex(chain[n])) {
    if (readsNonContiguousSource(chain[n], chain.take_front(n)) &&
        llvm::all_of(chain.drop_front(n), lowersInClosure))
      break;
    ++n;
  }
  return n;
}

// Hoists `chain` (feeding `loadOp`) into stride ops before `closure`, mapping
// capture block arguments through `outerValues` since the hoisted ops land
// outside the closure. Rewrites `loadOp` to read the new capture at the chain's
// outermost index. `DedupeCapturingClosureCaptures` folds duplicate captures
// later.
void hoistChain(LoadOp loadOp, ArrayRef<IndexTransformOpInterface> chain,
                OpBuilder &builder, CapturingFusionClosure closure,
                const IRMapping &outerValues) {
  Value outerTensor = outerValues.lookupOrDefault(loadOp.getTensor());

  Value tensor = outerTensor;
  for (IndexTransformOpInterface transform : chain)
    tensor = transform.createStridedView(builder, tensor, outerValues);
  BlockArgument newCaptureArg = closure.addCapture(tensor);

  IndexTransformOpInterface outermost = chain.back();
  loadOp.getTensorMutable().assign(newCaptureArg);
  loadOp.getIndexMutable().assign(outermost.getIndex());
}

// Whether `load` reads a tensor of one element, the same value at every index.
bool readsOneElement(LoadOp load) {
  auto type = dyn_cast<MO::TensorType>(load.getTensor().getType());
  return type && type.getNumElements() == 1;
}

// Length of the leading run of `chain` that feeds no index.
size_t indexFreePrefixLen(ArrayRef<IndexTransformOpInterface> chain) {
  return llvm::find_if(chain, transitivelyFeedsIndex) - chain.begin();
}

// Whether a view in `chain` needs a contiguous source over one that isn't.
bool stacksViewOnNonContiguousView(ArrayRef<IndexTransformOpInterface> chain) {
  for (size_t n = 0; n < chain.size(); ++n)
    if (readsNonContiguousSource(chain[n], chain.take_front(n)))
      return true;
  return false;
}

// Hoists the views a one-element tensor is read through as one broadcast to
// the shape the chain's outermost op addresses. Any chain of views reads that
// one element, so this replaces a reshape over a broadcast, which would need a
// contiguous source:
//
//   load %t[broadcast(reshape(%i))]  =>  %v = broadcast.stride(%t)
//                                        load %v[%i]
//
// Returns false, hoisting nothing, when `%t` has more dims than that shape.
bool hoistOneElementChain(LoadOp loadOp,
                          ArrayRef<IndexTransformOpInterface> chain,
                          OpBuilder &builder, CapturingFusionClosure closure,
                          const IRMapping &outerValues) {
  IndexTransformOpInterface outermost = chain.back();
  MOSH::ShapeAttr shape = outermost.getSignature().getOut();
  Value outerTensor = outerValues.lookupOrDefault(loadOp.getTensor());
  auto inputTy = M::MO::castFromTensorLike(outerTensor.getType());
  if (inputTy.getShape().getRank() > shape.getRank())
    return false;

  MLIRContext *ctx = loadOp.getContext();
  auto spec = BroadcastSpecAttr::get(
      ctx, ViewSignatureAttr::get(ctx, inputTy.getShape(), shape));
  Value view = BroadcastStrideOp::create(
      builder, loadOp.getLoc(),
      M::MO::TensorType::get(shape, inputTy.getElementType()), spec,
      outerTensor);
  loadOp.getTensorMutable().assign(closure.addCapture(view));
  loadOp.getIndexMutable().assign(outermost.getIndex());
  return true;
}

void loopInvariantViewMotionInClosure(CapturingFusionClosure closure) {
  Region &body = closure.getBody();
  OpBuilder builder(closure.getOperation());
  builder.setInsertionPoint(closure.getOperation());

  IRMapping outerValues;
  Block::BlockArgListType captureArgs = closure.getCaptureBlockArgs();
  ValueRange captures = closure.getCaptures();
  for (auto [arg, capture] : llvm::zip_equal(captureArgs, captures))
    outerValues.map(arg, capture);

  SmallVector<LoadOp> loads;
  body.walk([&](LoadOp op) { loads.push_back(op); });

  for (LoadOp loadOp : loads) {
    SmallVector<IndexTransformOpInterface> chain =
        collectIndexTransformChain(loadOp.getIndex());
    ArrayRef<IndexTransformOpInterface> indexFree =
        ArrayRef(chain).take_front(indexFreePrefixLen(chain));
    if (readsOneElement(loadOp) && stacksViewOnNonContiguousView(indexFree) &&
        hoistOneElementChain(loadOp, indexFree, builder, closure, outerValues))
      continue;
    size_t prefix = hoistablePrefixLen(chain);
    if (prefix == 0)
      continue;
    chain.truncate(prefix);
    hoistChain(loadOp, chain, builder, closure, outerValues);
  }

  // Erase closest-to-load first so each outer hop is unused when reached.
  SmallVector<IndexTransformOpInterface> transforms;
  body.walk([&](IndexTransformOpInterface op) { transforms.push_back(op); });
  for (IndexTransformOpInterface transform : llvm::reverse(transforms))
    if (transform->use_empty())
      transform->erase();
}

struct LoopInvariantViewMotionPass
    : public MAP::impl::LoopInvariantViewMotionBase<
          LoopInvariantViewMotionPass> {
  using Base::Base;

  void runOnOperation() override {
    MO::GraphOp graphOp = getOperation();

    // Walk, since a kernel can sit inside control flow (e.g. mo.while).
    graphOp.walk(loopInvariantViewMotionInClosure);

    // Invariant: only index-transform ops that feed an index or lower inside
    // the closure remain.
    WalkResult invariant = graphOp.walk([&](IndexTransformOpInterface op) {
      if (transitivelyFeedsIndex(op) || lowersInClosure(op))
        return WalkResult::advance();
      op.emitError(
          "LoopInvariantViewMotion: an index-transform op survived hoisting "
          "-- this is a bug in the pass, not in the input IR");
      return WalkResult::interrupt();
    });
    if (invariant.wasInterrupted())
      signalPassFailure();
  }
};

} // namespace

} // namespace M::MAP
