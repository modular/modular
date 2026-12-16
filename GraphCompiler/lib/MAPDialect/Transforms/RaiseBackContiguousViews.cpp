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
// Raises unfused slice/reshape `map.iter.elementwise` view kernels back to
// MO/MOGG ops that lower without a copy.
//
//===----------------------------------------------------------------------===//

#include "GraphCompiler/MAPDialect/Dialect/MAPOps.h"
#include "GraphCompiler/MAPDialect/Transforms/MAPTransforms.h"
#include "GraphCompiler/MODialect/MODialect.h"
#include "GraphCompiler/MODialect/MOOps.h"
#include "GraphCompiler/MOGGDialect/MOGGDialect.h"
#include "GraphCompiler/MOGGDialect/MOGGOps.h"
#include "GraphCompiler/MOSHDialect/MOSHAttrs.h"
#include "GraphCompiler/MOSHDialect/MOSHDialect.h"
#include "GraphCompiler/MOSHDialect/MOSHOps.h"
#include "Mojo/KGENDialect/KGENAttrs.h"

#include "mlir/IR/Builders.h"
#include "llvm/ADT/SmallVector.h"

using namespace M;
using namespace mlir;

namespace M::MAP {

#define GEN_PASS_DEF_RAISEBACKCONTIGUOUSVIEWS
#include "GraphCompiler/MAPDialect/Transforms/MAPTransforms.h.inc"

namespace {

// The dimension a contiguous slice cuts and its bounds there: constants, or
// parameter expressions read at runtime.
struct ContiguousSlice {
  int64_t dim;
  TypedAttr start;
  TypedAttr stop;
};

std::optional<ContiguousSlice> matchContiguousSlice(IterElementwiseOp op,
                                                    SliceIndexOp slice);

// Returns the index-transform chain of `op`'s body if that body is a pure view:
// a run of `map.index.slice`/`map.index.reshape` ops threading the loop index
// into a single load of the sole data input, feeding the store -- i.e. exactly
//   [t_1, ..., t_n, load, store]
// where `t_1` consumes the loop index, each `t_{i+1}` consumes `t_i`'s result
// (single-use), and `load` reads `t_n`'s result from input-0's block arg. The
// returned ops are in body order. Empty if the body is anything else, e.g. a
// compute kernel or a broadcast/transpose view. A chain arises when `ViewFuser`
// fuses adjacent views into one kernel.
SmallVector<Operation *> matchViewChain(IterElementwiseOp op) {
  SmallVector<Operation *> empty;
  if (op.getNumResults() != 1)
    return empty;
  Block &body = op.getBody().front();
  auto &ops = body.getOperations();

  SmallVector<Operation *> transforms;
  auto it = ops.begin();
  for (; it != ops.end() && isa<SliceIndexOp, ReshapeIndexOp>(&*it); ++it)
    transforms.push_back(&*it);
  if (transforms.empty())
    return empty;

  auto load = it != ops.end() ? dyn_cast<LoadOp>(&*it++) : nullptr;
  auto store = it != ops.end() ? dyn_cast<StoreOp>(&*it++) : nullptr;
  if (!load || !store || it != ops.end())
    return empty;

  // Each transform takes its index as operand 0.
  Value cursor = store.getIndex();
  for (Operation *t : transforms) {
    if (t->getOperand(0) != cursor || !t->getResult(0).hasOneUse())
      return empty;
    cursor = t->getResult(0);
  }
  if (load.getIndex() != cursor)
    return empty;
  if (load.getTensor() != body.getArgument(0))
    return empty;

  // Reshape is always raise-able; every slice must be contiguous.
  for (Operation *t : transforms)
    if (auto slice = dyn_cast<SliceIndexOp>(t))
      if (!matchContiguousSlice(op, slice))
        return empty;
  return transforms;
}

// Matches `x[0:n]` on a static input, where `n` is symbolic, and returns the
// sliced dim. For `[1, 512] -> [n, 512]` the runtime slices dim 1, not dim 0,
// so the start must be 0 for both to give the same view.
std::optional<int64_t> matchSymbolicPrefixSliceDim(SliceSpecAttr spec) {
  MOSH::ShapeAttr out = spec.getSignature().getOut();
  SmallVector<int64_t> inDims = spec.getSignature().getIn().getIntDims();
  SmallVector<int64_t> outDims = out.getIntDims();

  uint64_t k = llvm::find_if(outDims, ShapedType::isDynamic) - outDims.begin();
  if (k == outDims.size() || !MO::TensorType::isParameterizedDimParam(out[k]))
    return std::nullopt;
  for (auto [i, inDim] : llvm::enumerate(inDims)) {
    if (i < k && (inDim != 1 || outDims[i] != 1))
      return std::nullopt;
    if (i > k && inDim != outDims[i])
      return std::nullopt;
  }

  if (!llvm::all_of(spec.getStarts().asArrayRef(),
                    [](int64_t start) { return start == 0; }) ||
      !llvm::all_of(spec.getSteps().asArrayRef(),
                    [](int64_t step) { return step == 1; }))
    return std::nullopt;
  return k;
}

// Returns the sliced dimension `k` if `spec` is a static contiguous slice:
// every dimension but `k` keeps its input's full extent, and `k`'s
// start/stop/step are static with step 1.
std::optional<int64_t> matchStaticContiguousSliceDim(SliceSpecAttr spec) {
  SmallVector<int64_t> inDims = spec.getSignature().getIn().getIntDims();
  SmallVector<int64_t> outDims = spec.getSignature().getOut().getIntDims();
  if (llvm::any_of(inDims, ShapedType::isDynamic) ||
      llvm::any_of(outDims, ShapedType::isDynamic))
    return std::nullopt;

  int64_t k = findContiguousSliceDim(inDims);
  for (auto [i, inDim] : llvm::enumerate(inDims))
    if (static_cast<int64_t>(i) != k && inDim != outDims[i])
      return std::nullopt;

  ArrayRef<int64_t> starts = spec.getStarts().asArrayRef();
  ArrayRef<int64_t> stops = spec.getStops().asArrayRef();
  ArrayRef<int64_t> steps = spec.getSteps().asArrayRef();
  if (k == static_cast<int64_t>(inDims.size()) ||
      ShapedType::isDynamic(starts[k]) || ShapedType::isDynamic(stops[k]) ||
      steps[k] != 1)
    return std::nullopt;

  return k;
}

// Returns the values of `bounds`, the starts, stops or steps of a slice in
// `op`'s body, when `op` reads them from a constant or a parameter
// expression.
MOSH::ShapeAttr getSliceBounds(IterElementwiseOp op, Value bounds) {
  Block::BlockArgListType args = op.getInputBlockArgs();
  auto *arg = llvm::find(args, bounds);
  if (arg == args.end())
    return nullptr;
  auto tensor = cast<MO::TensorValue>(op.getInputs()[arg - args.begin()]);
  if (std::optional<SmallVector<int64_t>> values =
          MO::tryGetConstantIntVector(tensor))
    return MOSH::ShapeAttr::get(*values, MOSH::ShapeType::get(op.getContext()));
  auto toTensor = tensor.getDefiningOp<MO::Shape::ToTensorOp>();
  auto param = toTensor
                   ? toTensor.getInput().getDefiningOp<MOSH::ParamToValueOp>()
                   : nullptr;
  return param ? dyn_cast<MOSH::ShapeAttr>(param.getValue()) : nullptr;
}

// Returns true when `dim` can't be negative: a constant at least 0, a
// symbolic dimension, or a sum or product of those.
bool isKnownNonNegative(TypedAttr dim) {
  if (std::optional<int64_t> value = MOSH::ShapeAttr::getStaticDim(dim))
    return *value >= 0;
  if (isa<KGEN::ParamDeclRefAttr>(dim))
    return true;
  auto expr = dyn_cast<KGEN::ParamOperatorAttr>(dim);
  return expr &&
         llvm::is_contained(
             {KGEN::POC::Add, KGEN::POC::Mul, KGEN::POC::MulNoWrap},
             expr.getOpcode()) &&
         llvm::all_of(expr.getOperands(), isKnownNonNegative);
}

// Matches a contiguous slice whose shapes are symbolic, from the bounds `op`
// reads: every dimension before `k` has extent 1, every one after it is
// whole, and `k` has step 1.
//
//   [D0, D1] -> [D2, D3], starts [A, 0], stops [A + D2, max]: cuts dim 0 at A
//
// The view cuts the first dimension whose runtime extent isn't 1: a later one
// when a symbolic `k` is 1. There, a start that is never negative is 0 or
// gives an empty view, and a negative one counts back from the wrong end.
std::optional<ContiguousSlice>
matchSymbolicContiguousSlice(IterElementwiseOp op, SliceIndexOp slice) {
  MOSH::ShapeAttr in = slice.getSpec().getSignature().getIn();
  MOSH::ShapeAttr out = slice.getSpec().getSignature().getOut();
  MOSH::ShapeAttr starts = getSliceBounds(op, slice.getStarts());
  MOSH::ShapeAttr stops = getSliceBounds(op, slice.getStops());
  MOSH::ShapeAttr steps = getSliceBounds(op, slice.getSteps());
  auto rank = static_cast<int64_t>(in.getRank());
  auto coversRank = [&](MOSH::ShapeAttr bounds) {
    return bounds && static_cast<int64_t>(bounds.getSize()) == rank;
  };
  if (!coversRank(starts) || !coversRank(stops) || !coversRank(steps))
    return std::nullopt;

  auto getStatic = [](TypedAttr dim) {
    return MOSH::ShapeAttr::getStaticDim(dim);
  };
  auto isWhole = [&](int64_t i) {
    if (out[i] == in[i])
      return true;
    std::optional<int64_t> stop = getStatic(stops[i]);
    std::optional<int64_t> extent = getStatic(in[i]);
    bool reachesEnd = stops[i] == in[i] ||
                      (stop && (*stop == std::numeric_limits<int64_t>::max() ||
                                (extent && *stop >= *extent)));
    return getStatic(starts[i]) == 0 && getStatic(steps[i]) == 1 && reachesEnd;
  };

  int64_t k = findContiguousSliceDim(in.getIntDims());
  if (k == rank || getStatic(steps[k]) != 1)
    return std::nullopt;
  if (!getStatic(in[k]) && !isKnownNonNegative(starts[k]))
    return std::nullopt;
  for (int64_t i = 0; i < rank; ++i)
    if (i != k && !isWhole(i))
      return std::nullopt;
  return ContiguousSlice{k, starts[k], stops[k]};
}

// Returns the dimension and bounds of `slice`, a slice in `op`'s body, if it
// is contiguous.
std::optional<ContiguousSlice> matchContiguousSlice(IterElementwiseOp op,
                                                    SliceIndexOp slice) {
  SliceSpecAttr spec = slice.getSpec();
  MLIRContext *ctx = spec.getContext();
  if (std::optional<int64_t> k = matchStaticContiguousSliceDim(spec))
    return ContiguousSlice{*k,
                           MOSH::ShapeAttr::getDim(ctx, spec.getStarts()[*k]),
                           MOSH::ShapeAttr::getDim(ctx, spec.getStops()[*k])};
  // A symbolic prefix's extent is also its stop.
  if (spec.getSignature().getIn().isStatic())
    if (std::optional<int64_t> k = matchSymbolicPrefixSliceDim(spec))
      return ContiguousSlice{*k, MOSH::ShapeAttr::getDim(ctx, 0),
                             spec.getSignature().getOut()[*k]};
  return matchSymbolicContiguousSlice(op, slice);
}

// Returns `value` as a scalar host tensor: a constant, or a parameter
// expression read at runtime.
Value createHostIndex(OpBuilder &builder, Location loc, TypedAttr value,
                      DeviceRefAttr host) {
  if (std::optional<int64_t> constant = MOSH::ShapeAttr::getStaticDim(value))
    return MO::ConstantOp::create(builder, loc, *constant, host);
  Value index = MOSH::ParamToValueOp::create(builder, loc, value);
  return MO::IndexToTensorOp::create(
      builder, loc,
      MO::TensorType::getScalarType(builder.getIntegerType(64, true), host),
      index);
}

// Raises a `matchViewChain` kernel to standalone zero-copy ops: each slice
// becomes `mogg.slice` and each reshape `mo.static.reshape`.
//
// The body threads the loop index (output space) through the transforms into
// the input load, so the transforms run output->input; the data ops are their
// reverse (input->output). E.g. body `slice -> reshape -> load(in)` raises to
// `reshape(in) -> slice(...)` on the buffer.
bool raiseViewChain(IterElementwiseOp op, unsigned &numSlicesRaised,
                    unsigned &numReshapesRaised) {
  SmallVector<Operation *> chain = matchViewChain(op);
  if (chain.empty())
    return false;

  OpBuilder builder(op);
  Value cur = op.getInputs()[0];
  unsigned slicesHere = 0, reshapesHere = 0;
  for (Operation *t : llvm::reverse(chain)) {
    auto curType = cast<MO::TensorType>(cur.getType());
    // The last data op (first body transform) yields the kernel's result type.
    bool isLast = (t == chain.front());
    if (auto reshape = dyn_cast<ReshapeIndexOp>(t)) {
      Type outType = isLast ? op.getResultTypes()[0]
                            : Type(curType.cloneWith(
                                  reshape.getSpec().getSignature().getOut()));
      cur = MO::Static::ReshapeOp::create(builder, op.getLoc(),
                                          TypeRange{outType}, ValueRange{cur})
                ->getResult(0);
      ++reshapesHere;
    } else {
      auto slice = cast<SliceIndexOp>(t);
      MAP::SliceSpecAttr spec = slice.getSpec();
      ContiguousSlice contiguous = *matchContiguousSlice(op, slice);
      // The slice's start operand is a host tensor; reuse its device for the
      // scalar bounds.
      auto hostDevice =
          cast<MO::TensorType>(slice->getOperand(1).getType()).getDeviceRef();
      Value startK =
          createHostIndex(builder, op.getLoc(), contiguous.start, hostDevice);
      Value stopK =
          createHostIndex(builder, op.getLoc(), contiguous.stop, hostDevice);
      Type outType =
          isLast ? op.getResultTypes()[0]
                 : Type(curType.cloneWith(spec.getSignature().getOut()));
      cur = MOGG::SliceOp::create(builder, op.getLoc(), outType, cur, startK,
                                  stopK)
                ->getResult(0);
      ++slicesHere;
    }
  }
  op->replaceAllUsesWith(ValueRange{cur});
  op->erase();
  numSlicesRaised += slicesHere;
  numReshapesRaised += reshapesHere;
  return true;
}

struct RaiseBackContiguousViewsPass
    : public MAP::impl::RaiseBackContiguousViewsBase<
          RaiseBackContiguousViewsPass> {
  using Base::Base;

  void runOnOperation() override {
    MO::GraphOp graphOp = getOperation();
    // Walk, since a view kernel can sit inside control flow (e.g.
    // mo.parallel).
    unsigned slices = 0, reshapes = 0;
    SmallVector<IterElementwiseOp> foreachOps;
    graphOp.walk([&](IterElementwiseOp op) { foreachOps.push_back(op); });
    for (IterElementwiseOp op : foreachOps)
      raiseViewChain(op, slices, reshapes);
    numSlicesRaised = slices;
    numReshapesRaised = reshapes;
  }
};

} // namespace

bool isRaisableViewChain(IterElementwiseOp op) {
  return !matchViewChain(op).empty();
}

int64_t findContiguousSliceDim(ArrayRef<int64_t> inDims) {
  for (auto [i, dim] : llvm::enumerate(inDims))
    if (dim != 1)
      return i;
  return inDims.size();
}

} // namespace M::MAP
