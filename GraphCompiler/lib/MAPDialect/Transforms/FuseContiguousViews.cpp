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
// Fuses each `mo.static.reshape` and `mogg.slice` into the `map.iter.opaque`
// kernels that read it, as a zero-copy stride view in the kernel's body. Every
// reader of a `mogg.slice` is such a kernel, so none is left to lower.
//
//===----------------------------------------------------------------------===//

#include "GraphCompiler/MAPDialect/Dialect/MAPOps.h"
#include "GraphCompiler/MAPDialect/Transforms/MAPTransforms.h"
#include "GraphCompiler/MODialect/MODialect.h"
#include "GraphCompiler/MODialect/MOOps.h"
#include "GraphCompiler/MOGGDialect/MOGGOps.h"
#include "Support/AssertStream.h"

#include "mlir/IR/Builders.h"
#include "llvm/ADT/DenseMap.h"

using namespace M;
using namespace mlir;

namespace M::MAP {

#define GEN_PASS_DEF_FUSECONTIGUOUSVIEWS
#include "GraphCompiler/MAPDialect/Transforms/MAPTransforms.h.inc"

namespace {

// The `map.index.slice.stride` spec of `slice`. Every bound is read at runtime
// from `slice`'s operands; the spec only states what the view's layout may
// assume. The cut dimension's start stays dynamic, so kernels that read
// different ranges of one tensor compile once.
SliceSpecAttr getSliceSpec(MOGG::SliceOp slice) {
  MOSH::ShapeAttr in =
      cast<MO::TensorType>(slice.getInput().getType()).getShape();
  MOSH::ShapeAttr out = slice.getType().getShape();
  SmallVector<int64_t> inDims = in.getIntDims();
  int64_t rank = inDims.size();
  SmallVector<int64_t> starts(rank, 0), stops(rank, ShapedType::kDynamic),
      steps(rank, 1);
  if (int64_t k = findContiguousSliceDim(inDims); k < rank)
    starts[k] = ShapedType::kDynamic;

  MLIRContext *ctx = slice.getContext();
  return SliceSpecAttr::get(ctx, ViewSignatureAttr::get(ctx, in, out),
                            DenseI64ArrayAttr::get(ctx, starts),
                            DenseI64ArrayAttr::get(ctx, stops),
                            DenseI64ArrayAttr::get(ctx, steps));
}

// Rewrites each input of `kernel` that a reshape or contiguous slice produces
// to read the view's input through a stride view at the top of the body. The
// view keeps the view op's result type, so the call operands and closure
// captures that read the old input stay well typed. The old input and the view
// op are left to the canonicalizer.
unsigned fuseViewsInto(IterOpaqueOp kernel) {
  MLIRContext *ctx = kernel.getContext();
  Block &body = kernel.getBody().front();

  llvm::DenseMap<Operation *, Value> views;
  unsigned numFused = 0;
  // A view's input can be a view too (e.g. a reshape of a slice), so the
  // inputs this appends are visited as well.
  for (unsigned idx = 0; idx < kernel.getInputs().size(); ++idx) {
    Operation *viewOp = kernel.getInputs()[idx].getDefiningOp();
    if (!isa_and_nonnull<MO::Static::ReshapeOp, MOGG::SliceOp>(viewOp))
      continue;

    Value &view = views[viewOp];
    if (!view) {
      // Each view goes at the top of the body, ahead of any view built over
      // it.
      OpBuilder builder = OpBuilder::atBlockBegin(&body);
      unsigned first = kernel.getInputs().size();
      Value input = viewOp->getOperand(0);
      auto viewTy = cast<MO::TensorType>(viewOp->getResult(0).getType());
      if (auto reshape = dyn_cast<MO::Static::ReshapeOp>(viewOp)) {
        kernel.insertInputsAt(first, input);
        auto spec = ReshapeSpecAttr::get(
            ctx, ViewSignatureAttr::get(
                     ctx, cast<MO::TensorType>(input.getType()).getShape(),
                     viewTy.getShape()));
        view = ReshapeStrideOp::create(builder, reshape.getLoc(), viewTy, spec,
                                       kernel.getInputBlockArgs()[first]);
      } else {
        auto slice = cast<MOGG::SliceOp>(viewOp);
        kernel.insertInputsAt(first, {input, slice.getStarts(),
                                      slice.getStops(), slice.getSteps()});
        Block::BlockArgListType args =
            kernel.getInputBlockArgs().slice(first, 4);
        view = SliceStrideOp::create(builder, slice.getLoc(), viewTy,
                                     getSliceSpec(slice), args[0], args[1],
                                     args[2], args[3]);
      }
    }
    kernel.getInputBlockArgs()[idx].replaceAllUsesWith(view);
    ++numFused;
  }
  return numFused;
}

struct FuseContiguousViewsPass
    : public MAP::impl::FuseContiguousViewsBase<FuseContiguousViewsPass> {
  using Base::Base;

  void runOnOperation() override {
    // Walk, since a kernel can sit inside control flow (e.g. mo.while).
    SmallVector<IterOpaqueOp> kernels;
    getOperation().walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (!readsViewsInPlace(op))
        return WalkResult::advance();
      ASSERT_STREAM(isa<IterOpaqueOp>(op),
                    "every kernel is outlined before views fuse: " << *op);
      kernels.push_back(cast<IterOpaqueOp>(op));
      return WalkResult::skip();
    });

    unsigned fused = 0;
    for (IterOpaqueOp kernel : kernels)
      fused += fuseViewsInto(kernel);
    numViewsFused = fused;
  }
};

} // namespace

} // namespace M::MAP
