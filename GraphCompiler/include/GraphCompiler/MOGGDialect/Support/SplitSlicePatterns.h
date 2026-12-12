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
// Patterns converting between adjacent slice ops and a single split op, shared
// by SymbolicOptimization.cpp and PatternFusion.cpp.
//
//===----------------------------------------------------------------------===//

#ifndef GENERICML_GRAPHCOMPILER_MOGGSUPPORT_SPLITSLICEPATTERNS_H
#define GENERICML_GRAPHCOMPILER_MOGGSUPPORT_SPLITSLICEPATTERNS_H

#include "GraphCompiler/MODialect/MODevices.h"
#include "GraphCompiler/MODialect/ShapeFunctions.h"
#include "GraphCompiler/MOSHDialect/MOSHAttrs.h"
#include "GraphCompiler/MOSHDialect/MOSHOps.h"
#include "GraphCompiler/Support/Dims.h"
#include "Mojo/KGENDialect/KGENAttrs.h"

#include <limits>

namespace M::MO {

/// Replaces slice ops that together partition one axis of a common input with
/// a single split op.
template <bool AllowDynamicStop = false>
struct SliceToSplitPattern
    : public DeviceAwareRewritePattern<OpRewritePattern, SliceOp> {
  SliceToSplitPattern(MLIRContext *ctx) : DeviceAwareRewritePattern(ctx, 2) {}

  LogicalResult
  deviceAwareMatchAndRewrite(SliceOp op,
                             DeviceAwareRewriter &rewriter) const override {
    SmallVector<SliceOp> sliceOps;
    Value input = op.getInput();
    for (auto user : input.getUsers()) {
      auto sliceOp = dyn_cast<SliceOp>(user);
      if (sliceOp && sliceOp->getBlock() == op->getBlock())
        sliceOps.push_back(sliceOp);
    }

    if (sliceOps.size() == 1)
      return rewriter.notifyMatchFailure(op, "Only one slice op");

    if (!llvm::all_of(sliceOps, [](SliceOp sliceOp) {
          bool startStepConstant =
              sliceOp.getStart().getDefiningOp<ConstantOp>() &&
              sliceOp.getStep().getDefiningOp<ConstantOp>();
          if constexpr (AllowDynamicStop)
            return startStepConstant;
          else
            return startStepConstant &&
                   sliceOp.getStop().getDefiningOp<ConstantOp>();
        })) {
      return rewriter.notifyMatchFailure(
          op, "Start and step operands must be constants");
    }

    auto inputType = llvm::cast<TensorType>(input.getType());
    int64_t sliceDimension = -1;
    const auto sliceHasStaticRankKnownShapeAndSlicesOneDimension =
        [&](SliceOp sliceOp) {
          auto type = sliceOp.getResult().getType();
          if (!type.hasRank())
            return false;

          int64_t differentDimensions = 0;
          int64_t i = 0;
          for (auto [before, after] :
               llvm::zip(inputType.getDims(), type.getDims())) {
            if (before != after) {
              sliceDimension = i;
              ++differentDimensions;
            }
            ++i;
          }

          return differentDimensions == 1;
        };

    if (!llvm::all_of(sliceOps,
                      sliceHasStaticRankKnownShapeAndSlicesOneDimension)) {
      return rewriter.notifyMatchFailure(
          op, "All slices must have a static rank, a known shape and slice "
              "through only one dimension");
    }

    if (llvm::any_of(sliceOps, [&](SliceOp sliceOp) {
          return sliceOp.getType().getIntDim(sliceDimension) ==
                 ShapedType::kDynamic;
        })) {
      return rewriter.notifyMatchFailure(
          op, "Sliced dimension must be statically known for all slices");
    }

    int64_t nElements = 0;
    for (SliceOp sliceOp : sliceOps)
      nElements += sliceOp.getType().getIntDim(sliceDimension);

    if (nElements != inputType.getIntDim(sliceDimension)) {
      return rewriter.notifyMatchFailure(
          op, "Union of slices must cover all of the input");
    }

    const auto getSliceValue = [&](Value value) {
      return SmallVector<APInt>(
                 cast<IntArrayElementsAttr>(
                     value.getDefiningOp<ConstantOp>().getValue())
                     .getValues())[sliceDimension]
          .getSExtValue();
    };

    // Split results are consecutive chunks, so order slices by their real
    // start. `mo.slice` bounds are numpy-style (-8 on a 32-wide axis starts at
    // 24); `clampAxis` matches shape inference's normalization.
    const int64_t sliceDimSize = inputType.getIntDim(sliceDimension);
    const auto sliceStart = [&](SliceOp sliceOp) {
      return clampAxis(getSliceValue(sliceOp.getStart()), sliceDimSize);
    };
    // Use the result type's clamped extent; a stop bound may be negative or
    // `int64` max.
    const auto sliceSize = [&](SliceOp sliceOp) {
      return sliceOp.getType().getIntDim(sliceDimension);
    };

    // Strided slices can cover an axis while interleaving rather than
    // partitioning it (two step-2 slices of a 32-wide axis).
    if (llvm::any_of(sliceOps, [&](SliceOp sliceOp) {
          return getSliceValue(sliceOp.getStep()) != 1;
        })) {
      return rewriter.notifyMatchFailure(op, "Sliced dimension step must be 1");
    }

    // Under `AllowDynamicStop` the extent comes from the declared result type,
    // not shape inference, so it can run past the axis.
    if (llvm::any_of(sliceOps, [&](SliceOp sliceOp) {
          return sliceStart(sliceOp) + sliceSize(sliceOp) > sliceDimSize;
        })) {
      return rewriter.notifyMatchFailure(
          op, "Slice falls outside the sliced dimension");
    }

    std::sort(sliceOps.begin(), sliceOps.end(), [&](SliceOp lhs, SliceOp rhs) {
      return sliceStart(lhs) < sliceStart(rhs);
    });

    for (uint64_t i = 1; i < sliceOps.size(); ++i) {
      if (sliceStart(sliceOps[i]) <
          sliceStart(sliceOps[i - 1]) + sliceSize(sliceOps[i - 1])) {
        return rewriter.notifyMatchFailure(op, "Slices are overlapping");
      }
    }

    SmallVector<int64_t> splitSizes;
    for (SliceOp sliceOp : sliceOps)
      splitSizes.push_back(sliceSize(sliceOp));

    Location loc = op.getLoc();
    rewriter.setInsertionPoint(op);

    SmallVector<Type> splitTypes;
    for (SliceOp sliceOp : sliceOps)
      splitTypes.push_back(sliceOp.getType());
    auto splitSizesOp = rewriter.createHostConstant(loc, splitSizes);

    SmallVector<Value> originalSliceValues;
    for (SliceOp sliceOp : sliceOps)
      originalSliceValues.push_back(sliceOp.getResult());

    auto splitOp = rewriter.create<SplitOp>(loc, splitTypes, input,
                                            splitSizesOp.getResult(),
                                            llvm::APInt(64, sliceDimension));

    rewriter.replaceAllUsesWith(originalSliceValues, splitOp.getResults());
    for (SliceOp sliceOp : sliceOps)
      rewriter.eraseOp(sliceOp);

    return success();
  }
};

/// Replaces a split op with one slice op per result. Each result starts where
/// the one before it ends, so the extents along the axis give the bounds, and
/// they may be symbolic:
///
///   %r:2 = mo.split(%x, %sizes) [axis = 0]
///       : ([D0, 8], [2]) -> ([D1, 8], [D2, 8])
///   =>
///   %r0 = mo.slice(%x, [0, 0],  [D1, max],      [1, 1])
///   %r1 = mo.slice(%x, [D1, 0], [D1 + D2, max], [1, 1])
///
/// `SkipAxisZero` avoids clashing with MGP optimizations on axis 0.
template <bool SkipAxisZero = false>
struct SplitToSlicePattern
    : public DeviceAwareRewritePattern<OpRewritePattern, SplitOp> {
  SplitToSlicePattern(MLIRContext *ctx) : DeviceAwareRewritePattern(ctx, 2) {}

  LogicalResult
  deviceAwareMatchAndRewrite(SplitOp op,
                             DeviceAwareRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value in = op.getInput();

    if (!op.getOutputParamDecls().empty())
      return rewriter.notifyMatchFailure(op,
                                         "Op needs a shape function first.");

    TensorType inTy = cast<TensorType>(in.getType());
    if (!inTy.hasRank())
      return rewriter.notifyMatchFailure(op, "Pattern needs known input shape");
    size_t rank = inTy.getRank();

    if (llvm::any_of(op.getResultTypes(), [&](Type type) {
          auto tensor = cast<TensorType>(type);
          return !tensor.hasRank() || tensor.getRank() != rank;
        }))
      return rewriter.notifyMatchFailure(op, "Output shape is unknown.");

    int64_t axis = op.getAxisAttr().getInt();

    if constexpr (SkipAxisZero) {
      if (axis == 0)
        return rewriter.notifyMatchFailure(
            op, "Avoid clashing with MGP optimization when axis == 0");
    }

    axis = M::normalizeAxis(axis, rank);

    // An output can't fuse a slice in, so a split that an output reads stays
    // one kernel, unless its slices are contiguous and need no copy.
    bool contiguous = llvm::all_of(llvm::seq<int64_t>(0, axis), [&](int64_t i) {
      return inTy.getIntDim(i) == 1;
    });
    if (!contiguous && llvm::any_of(op->getUsers(), llvm::IsaPred<OutputOp>))
      return rewriter.notifyMatchFailure(op, "Split used in output.");

    MLIRContext *ctx = op.getContext();
    std::optional<SmallVector<int64_t>> constantSizes =
        tryGetConstantIntVector(op.getSplitSizes());
    SmallVector<TypedAttr> start(rank, rewriter.getDimAttr(0));
    SmallVector<TypedAttr> stop(
        rank, rewriter.getDimAttr(std::numeric_limits<int64_t>::max()));
    SmallVector<int64_t> step(rank, 1);
    DeviceRefAttr host = getHostDevice(op);
    Value stepVal = rewriter.create<ConstantOp>(loc, step, host);

    // Constant bounds stay constants; symbolic ones are read at runtime.
    auto createBounds = [&](ArrayRef<TypedAttr> dims) -> Value {
      auto shape = MOSH::ShapeAttr::get(dims, MOSH::ShapeType::get(ctx));
      if (std::optional<SmallVector<int64_t>> values =
              tryGetConstantIntVector(shape))
        return rewriter.create<ConstantOp>(loc, *values, host);
      Value bounds = rewriter.create<MOSH::ParamToValueOp>(loc, shape);
      return rewriter.create<Shape::ToTensorOp>(
          loc, TensorType::getVectorSI64Type(ctx, rank, host), bounds);
    };

    TypedAttr offset = rewriter.getDimAttr(0);
    for (auto [index, result] : llvm::enumerate(op.getResults())) {
      TypedAttr extent =
          constantSizes ? rewriter.getDimAttr((*constantSizes)[index])
                        : cast<TensorType>(result.getType()).getShape()[axis];
      start[axis] = offset;
      offset = KGEN::ParamOperatorAttr::get(KGEN::POC::Add, offset, extent);
      stop[axis] = offset;

      Value slice = rewriter.create<SliceOp>(loc, result.getType(), in,
                                             createBounds(start),
                                             createBounds(stop), stepVal);
      rewriter.replaceAllUsesWith(result, slice);
    }

    rewriter.eraseOp(op);
    return mlir::success();
  }
};

/// Replaces a concat of a consecutive run of one split's results with the
/// split's input, or with one slice over the run when the run is a subset:
///
///   %r:3 = mo.split(%x, [2, 3, 1]) [axis = 1]
///   mo.concat[1](%r#0, %r#1)         =>  mo.slice(%x, 0, 5, 1)   [.., 5, ..]
///   mo.concat[1](%r#0, %r#1, %r#2)   =>  %x
///
/// Must run where splits are still live: after `SplitToSlicePattern` the
/// inputs are slices and there is nothing to match.
struct ConcatOfSplitResultsPattern
    : public DeviceAwareRewritePattern<OpRewritePattern, ConcatOp> {
  ConcatOfSplitResultsPattern(MLIRContext *ctx)
      : DeviceAwareRewritePattern(ctx, 2) {}

  LogicalResult
  deviceAwareMatchAndRewrite(ConcatOp op,
                             DeviceAwareRewriter &rewriter) const override {
    if (op.getInputs().size() < 2)
      return rewriter.notifyMatchFailure(op, "No run of split results");

    auto split = op.getInputs().front().getDefiningOp<SplitOp>();
    if (!split)
      return rewriter.notifyMatchFailure(op, "Input is not a split result");
    rewriter.pushOp(split);

    std::optional<size_t> first = resultIndex(split, op.getInputs().front());
    if (!first)
      return rewriter.notifyMatchFailure(op, "Input is not a split result");
    for (auto [offset, input] : llvm::enumerate(op.getInputs())) {
      std::optional<size_t> index = resultIndex(split, input);
      if (!index || *index != *first + offset)
        return rewriter.notifyMatchFailure(
            op, "Inputs are not a run of split results");
    }

    auto splitType = cast<TensorType>(split.getInput().getType());
    int64_t rank = splitType.getRank();
    int64_t splitAxis = split.getAxisAttr().getInt();
    int64_t concatAxis = op.getAxisAttr().getInt();
    if (splitAxis < 0)
      splitAxis += rank;
    if (concatAxis < 0)
      concatAxis += rank;
    if (splitAxis != concatAxis)
      return rewriter.notifyMatchFailure(op, "Split and concat axes differ");

    std::optional<SmallVector<int64_t>> sizes =
        tryGetConstantIntVector(split.getSplitSizes());
    if (!sizes)
      return rewriter.notifyMatchFailure(op, "Split sizes are not constant");

    if (!rewriter.addOps())
      return rewriter.notifyMatchFailure(
          op, "matched ops have inconsistent devices");

    // The run is every result, in order: the concat is the split's input.
    if (*first == 0 && op.getInputs().size() == sizes->size()) {
      rewriter.replaceOp(op, split.getInput());
      return mlir::success();
    }

    int64_t start = 0;
    for (size_t i = 0; i < *first; ++i)
      start += (*sizes)[i];
    int64_t stop = start;
    for (size_t i = 0; i < op.getInputs().size(); ++i)
      stop += (*sizes)[*first + i];

    SmallVector<int64_t> sliceStart(rank, 0);
    SmallVector<int64_t> sliceStop(rank, std::numeric_limits<int64_t>::max());
    SmallVector<int64_t> step(rank, 1);
    sliceStart[splitAxis] = start;
    sliceStop[splitAxis] = stop;

    Location loc = op.getLoc();
    DeviceRefAttr host = getHostDevice(op);
    Value stepValue = rewriter.create<ConstantOp>(loc, step, host);
    Value startValue = rewriter.create<ConstantOp>(loc, sliceStart, host);
    Value stopValue = rewriter.create<ConstantOp>(loc, sliceStop, host);
    rewriter.replaceOpWithNewOp<SliceOp>(op, op.getType(), split.getInput(),
                                         startValue, stopValue, stepValue);
    return mlir::success();
  }

  /// The index of `value` among `split`'s results, or null for any other value.
  static std::optional<size_t> resultIndex(SplitOp split, Value value) {
    for (auto [index, result] : llvm::enumerate(split.getResults()))
      if (result == value)
        return index;
    return std::nullopt;
  }
};

} // namespace M::MO

#endif // GENERICML_GRAPHCOMPILER_MOGGSUPPORT_SPLITSLICEPATTERNS_H
