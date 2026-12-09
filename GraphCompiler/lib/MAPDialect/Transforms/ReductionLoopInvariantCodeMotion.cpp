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
// Moves the work of a rowwise kernel's map phases that is the same for the
// whole row to row level, so it runs once per row instead of once per element:
//
//   map.iter.map index (%i) {           %inv = rsqrt(%acc)
//     %inv = rsqrt(%acc)          =>    map.iter.map index (%i) {
//     %y = mul(%x[%i], %inv)              %y = mul(%x[%i], %inv)
//   }                                   }
//
// That includes the work in a phase's regions, such as a concat select's,
// which read the same row.
//
//===----------------------------------------------------------------------===//

#include "GraphCompiler/MAPDialect/Dialect/MAPOpInterfaces.h"
#include "GraphCompiler/MAPDialect/Dialect/MAPOps.h"
#include "GraphCompiler/MAPDialect/Transforms/MAPTransforms.h"
#include "Support/AssertStream.h"

#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/STLExtras.h"

using namespace M;
using namespace mlir;

namespace M::MAP {

#define GEN_PASS_DEF_REDUCTIONLOOPINVARIANTCODEMOTION
#include "GraphCompiler/MAPDialect/Transforms/MAPTransforms.h.inc"

namespace {

// Whether `value` is computed outside `phase`, once per row.
bool isRowValue(IterMapOp phase, Value value) {
  return !phase.getBody().isAncestor(value.getParentRegion());
}

// The extents of `shape` off the reduced axis `axis`, where `dims` is the loop
// dimension of each coordinate, or nullopt when one is unknown: two unknown
// extents may differ at run time.
std::optional<SmallVector<TypedAttr>>
getExtentsOffAxis(ArrayRef<int64_t> dims, MOSH::ShapeAttr shape, int64_t axis) {
  SmallVector<TypedAttr> extents;
  for (auto [dim, extent] : llvm::zip_equal(dims, shape.getValues())) {
    if (dim == axis)
      continue;
    if (isa<KGEN::UnknownAttr>(extent))
      return std::nullopt;
    extents.push_back(extent);
  }
  return extents;
}

// A row-level index, identified up to its coordinate along the row.
struct HoistedIndex {
  SmallVector<int64_t> loopDims;
  SmallVector<TypedAttr> extentsOffAxis;
  Value index;
};

// Re-indexes `load` by the row, before `phase`, when its index ignores the
// reduced axis. The index may move along that axis first, as in a concat
// select's region.
void hoistLoad(IterRowwiseOp dst, IterMapOp phase, LoadOp load,
               RewriterBase &rewriter) {
  std::optional<SmallVector<int64_t>> dims =
      IndexTransformOpInterface::traceLoopDims(
          load.getIndex(), phase.getIndexArg(), dst.getAxis());
  if (!dims || llvm::is_contained(*dims, dst.getAxis()) ||
      !isRowValue(phase, load.getTensor()))
    return;
  // A select region's argument is the select's index moved along the row,
  // which the load ignores, so the chain goes on from the select's index to
  // the phase's.
  SmallVector<Operation *> chain;
  Value root = load.getIndex();
  while (root != phase.getIndexArg()) {
    if (auto arg = dyn_cast<BlockArgument>(root)) {
      root = cast<ConcatSelectOp>(arg.getOwner()->getParentOp()).getIndex();
      continue;
    }
    Operation *def = root.getDefiningOp();
    chain.push_back(def);
    root = cast<IndexTransformOpInterface>(def).getIndex();
  }
  // Two indices whose coordinates are the same loop dims, over the same
  // extents off the row, differ at most along the row, which the load ignores,
  // so a transform that comes back to an index before it reuses that index.
  // One that keeps both goes, and copies read in a select's regions then match
  // for CSE. A slice off the row stays, since the ops after it address its
  // shape:
  //
  //   load %g[slice<[4] -> [1]>(broadcast<[1] -> [8, 128]>(%i))]
  IRMapping toRow;
  toRow.map(root, dst.getRowArg());
  auto loopDims = llvm::to_vector(
      llvm::seq<int64_t>(0, cast<IndexType>(root.getType()).getRank()));
  SmallVector<HoistedIndex> hoistedIndices;
  if (std::optional<SmallVector<TypedAttr>> extents =
          getExtentsOffAxis(loopDims, dst.getShape(), dst.getAxis()))
    hoistedIndices.push_back({loopDims, *extents, dst.getRowArg()});
  // Maps a select region's argument to the row index its select reads at,
  // through every select in between: a select's index may be another
  // select's region argument.
  auto mapRegionArgumentToRow = [&](Value index) {
    SmallVector<BlockArgument> arguments;
    while (!toRow.contains(index)) {
      auto argument = cast<BlockArgument>(index);
      arguments.push_back(argument);
      index =
          cast<ConcatSelectOp>(argument.getOwner()->getParentOp()).getIndex();
    }
    for (BlockArgument argument : arguments)
      toRow.map(argument, toRow.lookup(index));
  };
  for (Operation *def : llvm::reverse(chain)) {
    auto transform = cast<IndexTransformOpInterface>(def);
    mapRegionArgumentToRow(transform.getIndex());
    std::optional<SmallVector<int64_t>> next =
        transform.mapLoopDims(loopDims, dst.getAxis());
    ASSERT_STREAM(next, << "traceLoopDims mapped the whole chain");
    loopDims = std::move(*next);
    std::optional<SmallVector<TypedAttr>> extents = getExtentsOffAxis(
        loopDims, transform.getSignature().getIn(), dst.getAxis());
    auto *hoisted =
        extents ? llvm::find_if(hoistedIndices,
                                [&](const HoistedIndex &candidate) {
                                  return candidate.loopDims == loopDims &&
                                         candidate.extentsOffAxis == *extents;
                                })
                : hoistedIndices.end();
    Value index;
    if (hoisted != hoistedIndices.end()) {
      index = hoisted->index;
    } else {
      index = rewriter.clone(*def, toRow)->getResult(0);
      if (extents)
        hoistedIndices.push_back({loopDims, *extents, index});
    }
    toRow.map(def->getResult(0), index);
  }
  rewriter.replaceOp(load, rewriter.clone(*load, toRow)->getResults());
}

// Moves `call` before `phase` when every operand is a row value.
void hoistCall(IterRowwiseOp dst, IterMapOp phase, CallElementwiseOp call) {
  if (call.readsIndex() || !llvm::all_of(call.getArgs(), [&](Value arg) {
        return isRowValue(phase, arg);
      }))
    return;
  call->moveBefore(phase);
  call.getIndexMutable().assign(dst.getRowArg());
}

// Erases the ops of `region` and its nested regions that nothing reads.
void eraseDeadOps(Region &region, RewriterBase &rewriter) {
  for (Operation &op : llvm::make_early_inc_range(
           llvm::reverse(region.front().getOperations()))) {
    for (Region &inner : op.getRegions())
      eraseDeadOps(inner, rewriter);
    if (isOpTriviallyDead(&op))
      rewriter.eraseOp(&op);
  }
}

// Hoists `phase`'s row-invariant ops in order, so an op whose operands were
// hoisted before it follows them. That includes the ops in its regions, such
// as a concat select's.
void hoistRowInvariant(IterRowwiseOp dst, IterMapOp phase,
                       RewriterBase &rewriter) {
  SmallVector<Operation *> ops;
  phase.getBody().walk<WalkOrder::PreOrder>(
      [&](Operation *op) { ops.push_back(op); });
  for (Operation *op : ops) {
    rewriter.setInsertionPoint(phase);
    if (isa<ConstantScalarOp>(op))
      op->moveBefore(phase);
    else if (auto load = dyn_cast<LoadOp>(op))
      hoistLoad(dst, phase, load, rewriter);
    else if (auto call = dyn_cast<CallElementwiseOp>(op))
      hoistCall(dst, phase, call);
  }
  eraseDeadOps(phase.getBody(), rewriter);
}

struct ReductionLoopInvariantCodeMotionPass
    : public impl::ReductionLoopInvariantCodeMotionBase<
          ReductionLoopInvariantCodeMotionPass> {
  using Base::Base;

  void runOnOperation() override {
    IRRewriter rewriter(&getContext());
    getOperation().walk([&](IterRowwiseOp dst) {
      for (IterMapOp phase : llvm::make_early_inc_range(
               dst.getBody().front().getOps<IterMapOp>()))
        hoistRowInvariant(dst, phase, rewriter);
      return WalkResult::skip();
    });
  }
};

} // namespace

} // namespace M::MAP
