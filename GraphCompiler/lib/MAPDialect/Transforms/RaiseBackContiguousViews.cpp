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
#include "GraphCompiler/MODialect/ShapeFunctions.h"
#include "GraphCompiler/MOGGDialect/MOGGDialect.h"
#include "GraphCompiler/MOGGDialect/MOGGOps.h"
#include "GraphCompiler/MOSHDialect/MOSHAttrs.h"
#include "GraphCompiler/MOSHDialect/MOSHDialect.h"
#include "GraphCompiler/MOSHDialect/MOSHOps.h"
#include "Mojo/KGENDialect/KGENAttrs.h"
#include "Support/MDialect/MAttrs.h"

#include "mlir/IR/Builders.h"
#include "llvm/ADT/SmallVector.h"
#include <limits>

using namespace M;
using namespace mlir;

namespace M::MAP {

#define GEN_PASS_DEF_RAISEBACKCONTIGUOUSVIEWS
#include "GraphCompiler/MAPDialect/Transforms/MAPTransforms.h.inc"

namespace {

bool isContiguousSlice(IterElementwiseOp op, SliceIndexOpInterface slice);

// Returns the index-transform chain of `op`'s body if that body is a pure view:
// a run of slice and `map.index.reshape` ops threading the loop index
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
  for (; it != ops.end() && isa<SliceIndexOpInterface, ReshapeIndexOp>(&*it);
       ++it)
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
    if (auto slice = dyn_cast<SliceIndexOpInterface>(t))
      if (!isContiguousSlice(op, slice))
        return empty;
  return transforms;
}

// Returns true for `x[0:n]` on a static input, where `n` is symbolic.
bool isStaticPrefixSlice(SliceSpecAttr spec) {
  if (!spec.getSignature().getIn().isStatic())
    return false;
  MOSH::ShapeAttr out = spec.getSignature().getOut();
  SmallVector<int64_t> inDims = spec.getSignature().getIn().getIntDims();
  SmallVector<int64_t> outDims = out.getIntDims();

  uint64_t k = llvm::find_if(outDims, ShapedType::isDynamic) - outDims.begin();
  if (k == outDims.size() || !MO::TensorType::isParameterizedDimParam(out[k]))
    return false;
  for (auto [i, inDim] : llvm::enumerate(inDims)) {
    if (i < k && (inDim != 1 || outDims[i] != 1))
      return false;
    if (i > k && inDim != outDims[i])
      return false;
  }
  return llvm::all_of(spec.getStarts().asArrayRef(),
                      [](int64_t start) { return start == 0; }) &&
         llvm::all_of(spec.getSteps().asArrayRef(),
                      [](int64_t step) { return step == 1; });
}

// Returns the input of `op` that `arg`, a value in its body, reads, or nullptr
// when `arg` isn't one of its input block args.
Value getInputFor(IterElementwiseOp op, Value arg) {
  Block::BlockArgListType args = op.getInputBlockArgs();
  auto *it = llvm::find(args, arg);
  return it == args.end() ? nullptr : op.getInputs()[it - args.begin()];
}

// Returns the values of `bounds`, the starts, stops or steps of a slice in
// `op`'s body, when `op` reads them from a constant or a parameter
// expression.
MOSH::ShapeAttr getSliceBounds(IterElementwiseOp op, Value bounds) {
  Value input = getInputFor(op, bounds);
  if (!input)
    return nullptr;
  auto tensor = cast<MO::TensorValue>(input);
  if (std::optional<SmallVector<int64_t>> values =
          MO::tryGetConstantIntVector(tensor))
    return MOSH::ShapeAttr::get(*values, MOSH::ShapeType::get(op.getContext()));
  auto toTensor = tensor.getDefiningOp<MO::Shape::ToTensorOp>();
  auto param = toTensor
                   ? toTensor.getInput().getDefiningOp<MOSH::ParamToValueOp>()
                   : nullptr;
  return param ? dyn_cast<MOSH::ShapeAttr>(param.getValue()) : nullptr;
}

// Returns true when the bounds `op` reads make `slice` contiguous: `k`, the
// first dimension whose extent isn't 1, has step 1, and every other dimension
// has extent 1 or is read whole, from 0 with step 1.
//
//   [D0, D1] -> [D2, D3], starts [A, 0], stops [A + D2, max]: cuts dim 0 at A
bool hasContiguousBounds(IterElementwiseOp op, SliceIndexOp slice) {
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
    return false;

  auto getStatic = [](TypedAttr dim) {
    return MOSH::ShapeAttr::getStaticDim(dim);
  };
  auto isWhole = [&](int64_t i) {
    // One element: any start or step reads it.
    if (out[i] == in[i] && getStatic(in[i]) == 1)
      return true;
    if (getStatic(starts[i]) != 0 || getStatic(steps[i]) != 1)
      return false;
    std::optional<int64_t> stop = getStatic(stops[i]);
    std::optional<int64_t> extent = getStatic(in[i]);
    return out[i] == in[i] || stops[i] == in[i] ||
           (stop && (*stop == std::numeric_limits<int64_t>::max() ||
                     (extent && *stop >= *extent)));
  };

  int64_t k = findContiguousSliceDim(in.getIntDims());
  if (k == rank || getStatic(steps[k]) != 1)
    return false;
  for (int64_t i = 0; i < rank; ++i)
    if (i != k && !isWhole(i))
      return false;
  return true;
}

// Returns true when `spec`, which holds every start and step, describes a
// contiguous slice by the rule of `hasContiguousBounds`. It holds no stop to
// compare, so a dimension is whole when its extent is its input's.
bool hasContiguousStaticBounds(SliceSpecAttr spec) {
  MOSH::ShapeAttr in = spec.getSignature().getIn();
  MOSH::ShapeAttr out = spec.getSignature().getOut();
  ArrayRef<int64_t> starts = spec.getStarts().asArrayRef();
  ArrayRef<int64_t> steps = spec.getSteps().asArrayRef();
  auto rank = static_cast<int64_t>(in.getRank());

  auto isWhole = [&](int64_t i) {
    if (out[i] != in[i])
      return false;
    // One element: any start or step reads it.
    return MOSH::ShapeAttr::getStaticDim(in[i]) == 1 ||
           (starts[i] == 0 && steps[i] == 1);
  };

  int64_t k = findContiguousSliceDim(in.getIntDims());
  if (k == rank || steps[k] != 1)
    return false;
  for (int64_t i = 0; i < rank; ++i)
    if (i != k && !isWhole(i))
      return false;
  return true;
}

// Returns true if `slice`, a slice in `op`'s body, is contiguous.
bool isContiguousSlice(IterElementwiseOp op, SliceIndexOpInterface slice) {
  if (isStaticPrefixSlice(slice.getSpec()))
    return true;
  if (auto dynamic = dyn_cast<SliceIndexOp>(slice.getOperation()))
    return hasContiguousBounds(op, dynamic);
  return hasContiguousStaticBounds(slice.getSpec());
}

// Returns true when `op`'s readers let its view chain `chain` raise. A chain
// with a slice needs every reader to read views in place: a view at a runtime
// offset can't keep its buffer's alignment, so only a stride view in a kernel
// may read it.
bool readersAllowRaising(IterElementwiseOp op, ArrayRef<Operation *> chain) {
  if (chain.empty())
    return false;
  return llvm::none_of(chain, llvm::IsaPred<SliceIndexOpInterface>) ||
         llvm::all_of(op->getUsers(), readsViewsInPlace);
}

struct SliceBounds {
  Value starts, stops, steps;
};

// Returns host tensors for the bounds of `spec`, a contiguous slice that holds
// every start and step, written as `mo.slice` reads them. The spec holds no
// stop to copy: a dimension read whole stops at the maximum, and one that is
// cut stops at its start plus its extent.
SliceBounds getStaticSliceBounds(OpBuilder &builder, IterElementwiseOp op,
                                 SliceSpecAttr spec) {
  MLIRContext *ctx = op.getContext();
  Location loc = op.getLoc();
  MOSH::ShapeAttr in = spec.getSignature().getIn();
  MOSH::ShapeAttr out = spec.getSignature().getOut();
  SmallVector<int64_t> starts(spec.getStarts().asArrayRef());
  SmallVector<int64_t> steps(spec.getSteps().asArrayRef());
  constexpr int64_t kEnd = std::numeric_limits<int64_t>::max();
  MOSH::ShapeType shapeType = MOSH::ShapeType::get(ctx);
  auto dim = [&](int64_t value) -> TypedAttr {
    return MOSH::ShapeAttr::get(ArrayRef<int64_t>(value), shapeType)[0];
  };
  auto add = [](TypedAttr lhs, TypedAttr rhs) -> TypedAttr {
    return KGEN::ParamOperatorAttr::get(KGEN::POC::Add, lhs, rhs);
  };

  SmallVector<TypedAttr> stops;
  for (size_t d = 0; d < starts.size(); ++d) {
    if (steps[d] != 1) {
      // Only a dimension of extent 1 steps, and these bounds read its one
      // element.
      starts[d] = 0;
      steps[d] = 1;
      stops.push_back(dim(1));
    } else if (out[d] == in[d]) {
      stops.push_back(dim(kEnd));
    } else if (std::optional<int64_t> extent =
                   MOSH::ShapeAttr::getStaticDim(out[d])) {
      // A start counted from the end that runs to it has no stop below 0.
      int64_t stop = starts[d] + *extent;
      stops.push_back(dim(starts[d] < 0 && stop >= 0 ? kEnd : stop));
    } else if (starts[d] == 0) {
      stops.push_back(out[d]);
    } else {
      // A negative start is left on a symbolic dimension, which it counts
      // from the end of.
      TypedAttr start = dim(starts[d]);
      stops.push_back(add(starts[d] < 0 ? add(in[d], start) : start, out[d]));
    }
  }

  DeviceRefAttr host = getHostDevice(op.getOperation());
  auto constant = [&](ArrayRef<int64_t> values) -> Value {
    return MO::ConstantOp::create(builder, loc, values, host).getResult();
  };
  auto stopsShape = MOSH::ShapeAttr::get(stops, shapeType);
  Value stopsTensor;
  if (std::optional<SmallVector<int64_t>> values =
          MO::tryGetConstantIntVector(stopsShape)) {
    stopsTensor = constant(*values);
  } else {
    Value bounds = MOSH::ParamToValueOp::create(builder, loc, stopsShape);
    stopsTensor = MO::Shape::ToTensorOp::create(
        builder, loc,
        MO::TensorType::getVectorSI64Type(ctx, starts.size(), host), bounds);
  }
  return {constant(starts), stopsTensor, constant(steps)};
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
  if (!readersAllowRaising(op, chain))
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
      MAP::SliceSpecAttr spec = cast<SliceIndexOpInterface>(t).getSpec();
      Type outType =
          isLast ? op.getResultTypes()[0]
                 : Type(curType.cloneWith(spec.getSignature().getOut()));
      // A static slice has no bounds operands, so its bounds are built here.
      auto slice = dyn_cast<SliceIndexOp>(t);
      SliceBounds bounds = slice
                               ? SliceBounds{getInputFor(op, slice.getStarts()),
                                             getInputFor(op, slice.getStops()),
                                             getInputFor(op, slice.getSteps())}
                               : getStaticSliceBounds(builder, op, spec);
      cur = MOGG::SliceOp::create(builder, op.getLoc(), outType, cur,
                                  bounds.starts, bounds.stops, bounds.steps)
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
    // Readers first, so a slice sees whether its readers stay kernels.
    for (IterElementwiseOp op : llvm::reverse(foreachOps))
      raiseViewChain(op, slices, reshapes);
    numSlicesRaised = slices;
    numReshapesRaised = reshapes;
  }
};

} // namespace

bool readsViewsInPlace(Operation *user) { return isa<IterOpInterface>(user); }

bool isRaisableViewChain(IterElementwiseOp op) {
  return readersAllowRaising(op, matchViewChain(op));
}

int64_t findContiguousSliceDim(ArrayRef<int64_t> inDims) {
  for (auto [i, dim] : llvm::enumerate(inDims))
    if (dim != 1)
      return i;
  return inDims.size();
}

} // namespace M::MAP
