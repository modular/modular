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

#include "GraphCompiler/MODialect/Patterns/Fusion.h"

#include "GraphCompiler/MODialect/MOAttrs.h"
#include "GraphCompiler/MODialect/MODevices.h"
#include "GraphCompiler/MODialect/MOOps.h"
#include "GraphCompiler/MOGGDialect/Analysis/MojoRegistry.h"
#include "GraphCompiler/MOGGDialect/MOGGOps.h"
#include "GraphCompiler/MOGGDialect/Support/FusionUtils.h"
#include "GraphCompiler/MOGGDialect/Support/SplitSlicePatterns.h"
#include "GraphCompiler/MOSHDialect/MOSHAttrs.h"
#include "GraphCompiler/MOSHDialect/MOSHTypes.h"
#include "GraphCompiler/Matchers.h"
#include "GraphCompiler/Support/DataflowUtils.h"
#include "GraphCompiler/Support/Dims.h"
#include "MLRT/Driver/DeviceContext/DeviceContext.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Support/DeviceSpecs.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"

#include <cstdlib>
#include <limits>
#include <numeric>
#include <optional>
#if defined(__APPLE__)
#include <pthread.h>
#endif

using namespace M;
using namespace M::MO;
using namespace M::MOGG;
using namespace GraphCompiler::Matchers;

namespace M::MO {

void PackParamCache::put(MO::TensorType inputTy,
                         mlir::DictionaryAttr kgenParams,
                         MO::TensorType outputTy) {
  cache[inputTy][kgenParams] = outputTy;
}

MO::TensorType PackParamCache::get(MO::TensorType inputTy,
                                   mlir::DictionaryAttr kgenParams) {
  auto cacheIt = cache.find(inputTy);
  if (cacheIt == cache.end())
    return {};
  auto &kgenParamsToOutTy = cacheIt->second;
  auto it = kgenParamsToOutTy.find(kgenParams);
  if (it == kgenParamsToOutTy.end())
    return {};
  return it->second;
}

namespace {

// The size which we regard as too small to run the special matmuls.
constexpr int64_t kTinyMatmulFlops = 5000;
constexpr int64_t kTinyBMMatmulFlops = 512;

static bool isMatmulSmall(MO::MatmulOp matmul) {
  MO::TensorType aType = matmul.getInputA().getType();
  MO::TensorType bType = matmul.getInputB().getType();

  if (!aType.hasStaticShape() || !bType.hasStaticShape())
    return false;

  SmallVector<int64_t> aDims = aType.getIntDims();
  SmallVector<int64_t> bDims = bType.getIntDims();

  // M * K * N
  int64_t approxFlops = aDims[0] * aDims[1] * bDims[1];
  return approxFlops < kTinyMatmulFlops;
}

static bool isBMMSmall(MO::BatchMatmulOp matmul) {
  MO::TensorType aType = matmul.getInputA().getType();
  MO::TensorType bType = matmul.getInputB().getType();

  if (!aType.hasStaticShape() || !bType.hasStaticShape())
    return false;

  SmallVector<int64_t> aDims = aType.getIntDims();
  SmallVector<int64_t> bDims = bType.getIntDims();

  size_t rank = aType.getRank();
  int64_t batchSize = 1;
  for (size_t i = 0; i < aDims.size() - 2; ++i)
    batchSize *= aDims[i];

  // M * K * N
  int64_t approxFlops =
      batchSize * (aDims[rank - 2] * aDims[rank - 1] * bDims[rank - 1]);
  return approxFlops < kTinyBMMatmulFlops;
}

// Return the device attached to the op or the given `defaultTargetDevice` if
// it does not exist.
static DeviceRefAttr getTargetDevice(MO::MOHasDeviceInterface op,
                                     DeviceRefAttr defaultTargetDevice) {
  DeviceRefAttr graphDevice = op.getExecutionDevice();
  if (!graphDevice && defaultTargetDevice)
    graphDevice = defaultTargetDevice;

  return graphDevice;
}

Value lowerMatmulPackingFunc(Location loc, MO::DeviceAwareRewriter &rewriter,
                             MO::GraphOp graphOp, PackParamCache &cache,
                             Value weight, MO::TensorType inputType,
                             MO::TensorType resultType, bool transpose) {

  MO::TensorType weightsType = cast<MO::TensorType>(weight.getType());

  Type inputEleType = inputType.getElementType();
  Type weightsEleType = weightsType.getElementType();
  Type resultEleType = resultType.getElementType();

  // Propagate shape information for the "pack_b" mojo function (#27398).
  SmallVector<mlir::NamedAttribute> attrs;
  attrs.push_back(rewriter.getNamedAttr("a_type", TypeAttr::get(inputEleType)));
  attrs.push_back(rewriter.getNamedAttr(
      "a_shape", rewriter.getI64VectorAttr(inputType.getIntDims())));
  attrs.push_back(
      rewriter.getNamedAttr("b_type", TypeAttr::get(weightsEleType)));
  attrs.push_back(rewriter.getNamedAttr(
      "b_shape", rewriter.getI64VectorAttr(weightsType.getIntDims())));
  attrs.push_back(
      rewriter.getNamedAttr("c_type", TypeAttr::get(resultEleType)));
  attrs.push_back(rewriter.getNamedAttr(
      "c_shape", rewriter.getI64VectorAttr(resultType.getIntDims())));

  auto newParams = KGEN::ParamDeclArrayAttr::get(
      graphOp.getContext(),
      {graphOp.getNewDimParam("MMPackSh"), graphOp.getNewDimParam("MMPackSh")});

  // TODO(#18770) Find a better registration mechanism.
  SmallVector<mlir::NamedAttribute> shapeFuncAttrs = attrs;
  shapeFuncAttrs.push_back(
      rewriter.getNamedAttr("transpose_in_0", rewriter.getBoolAttr(transpose)));
  mlir::DictionaryAttr shapeFuncKgenParams =
      rewriter.getDictionaryAttr(shapeFuncAttrs);

  MO::TensorType packedWeightsType = cache.get(inputType, shapeFuncKgenParams);
  // If we haven't lowered the shape function, lower it now so we have
  // parameterized shapes.
  if (!packedWeightsType) {
    rewriter.create<MO::InvokeShapeFuncOp>(
        loc, SmallVector<Value>{weight}, "pack_matmul_b_shape_func", newParams,
        shapeFuncKgenParams, ArrayAttr{});

    SmallVector<TypedAttr> outputShapeDims;
    for (KGEN::ParamDeclAttr outputParamDecl : newParams)
      outputShapeDims.push_back(KGEN::ParamDeclRefAttr::get(outputParamDecl));

    auto moshShapeTy = MOSH::ShapeType::get(graphOp.getContext());
    auto shapeAttr = MOSH::ShapeAttr::get(outputShapeDims, moshShapeTy);
    auto packedWeightsLayout = rewriter.getAttr<MO::LayoutAttr>("KNkni");
    packedWeightsType =
        weightsType.cloneWith(shapeAttr).cloneWith(packedWeightsLayout);

    // Cache the result so the next type has a hit too.
    cache.put(inputType, shapeFuncKgenParams, packedWeightsType);
  }

  mlir::DictionaryAttr kgenParams = rewriter.getDictionaryAttr(attrs);
  return rewriter.create<MO::LayoutTransformOp>(
      loc, /*outputTypes=*/packedWeightsType, weight, kgenParams);
}

struct GatherSumPattern
    : public MO::DeviceAwareRewritePattern<OpRewritePattern, MO::ReduceAddOp> {
  GatherSumPattern(MLIRContext *ctx) : DeviceAwareRewritePattern(ctx, 2) {}

  LogicalResult
  deviceAwareMatchAndRewrite(MO::ReduceAddOp op,
                             MO::DeviceAwareRewriter &rewriter) const override {
    // The reduce.add input must be a mo.gather; its `axis` and the reduce
    // `axis` are attributes checked below.
    auto gatherOp = op.getInput().getDefiningOp<MO::GatherOp>();
    if (!gatherOp)
      return rewriter.notifyMatchFailure(op,
                                         "reduce.add input is not a gather");

    Value input = gatherOp.getInput();
    Value indices = gatherOp.getIndices();

    if (gatherOp.getAxisAttr().getInt() != 0)
      return rewriter.notifyMatchFailure(op, "gather axis must be 0");

    if (op.getReductionAxis() != 1)
      return rewriter.notifyMatchFailure(op, "reduce axis must be 1");

    // The fused op's builtin kernel handles only int32 indices and a rank-2
    // table; anything else must stay unfused (it compiled fine before this
    // fusion was revived, and the kernel would misread non-rank-2 indices).
    auto indicesTy = cast<MO::TensorType>(indices.getType());
    if (!indicesTy.getElementType().isSignedInteger(32) ||
        indicesTy.getRank() != 2)
      return rewriter.notifyMatchFailure(
          op, "gather_sum needs si32 rank-2 indices");

    auto inputTy = cast<MO::TensorType>(input.getType());
    if (inputTy.getRank() != 2)
      return rewriter.notifyMatchFailure(op, "gather_sum needs a rank-2 table");

    // gather_sum is single-device: only fuse when the gather and the
    // reduce sit on the same device, letting the device-aware rewriter
    // stamp the fused op with it.
    if (!rewriter.addOps({gatherOp}))
      return rewriter.notifyMatchFailure(
          op, "gather and reduce.add are not on one device");

    rewriter.replaceOpWithNewOp<MO::GatherSumOp>(
        op, op->getResultTypes(), SmallVector<Value>{input, indices});

    return mlir::success();
  }
};

// Decomposes `reduce.add(input, axis)` over a small, static-extent axis (the
// other dims may be dynamic) into a sum of per-index slices.
struct DecomposeSmallReduceAddPattern
    : public MO::DeviceAwareRewritePattern<OpRewritePattern, MO::ReduceAddOp> {
  // Only decompose reductions whose extent is in (1, kMaxDecomposeExtent];
  // larger extents would bloat the IR and can overflow the elementwise fusion
  // set, so they stay as a dedicated reduce kernel.
  static constexpr int64_t kMaxDecomposeExtent = 8;

  // Lower benefit than GatherSumPattern so the more specific gather+reduce
  // fusion wins when both could match.
  DecomposeSmallReduceAddPattern(MLIRContext *ctx)
      : DeviceAwareRewritePattern(ctx, 1) {}

  static bool feedsRmsNorm(Value v) {
    while (v.hasOneUse()) {
      Operation *user = *v.getUsers().begin();
      if (isa<MO::Composite::ReduceRMSNormOp>(user))
        return true;
      if (isa<MO::CastOp, MO::RebindOp>(user)) {
        v = user->getResult(0);
        continue;
      }
      return false;
    }
    return false;
  }

  LogicalResult
  deviceAwareMatchAndRewrite(MO::ReduceAddOp op,
                             MO::DeviceAwareRewriter &rewriter) const override {
    Value input = op.getInput();

    if (input.getDefiningOp<MO::GatherOp>())
      return rewriter.notifyMatchFailure(
          op, "gather + reduce handled by GatherSumPattern");

    // Only decompose when the result feeds an rms_norm; otherwise the slices +
    // adds have nothing to fuse into.
    if (!feedsRmsNorm(op.getResult()))
      return rewriter.notifyMatchFailure(
          op, "reduce.add result does not feed an rms_norm");

    auto inputType = dyn_cast<MO::TensorType>(input.getType());
    if (!inputType)
      return rewriter.notifyMatchFailure(op, "reduce input is not a tensor");

    std::optional<int64_t> axisOr = op.getReductionAxis();
    if (!axisOr)
      return rewriter.notifyMatchFailure(op, "reduce changes no dimension");
    int64_t rank = inputType.getRank();
    int64_t axis = *axisOr;

    // Only the *reduced* axis needs a static extent
    int64_t extent = inputType.getIntDim(axis);
    if (mlir::ShapedType::isDynamic(extent))
      return rewriter.notifyMatchFailure(op, "reduce axis extent not static");
    if (extent <= 1 || extent > kMaxDecomposeExtent)
      return rewriter.notifyMatchFailure(
          op, "reduce extent not in (1, kMaxDecomposeExtent]");

    Location loc = op.getLoc();
    // Every per-index slice and every partial sum has the reduce.add result
    // type (the input shape with `axis` collapsed to 1).
    Type sliceType = op.getResult().getType();

    SmallVector<int64_t> step(rank, 1);
    Value stepVal = rewriter.createHostConstant(loc, step);

    Value acc;
    for (int64_t k = 0; k < extent; ++k) {
      SmallVector<int64_t> start(rank, 0);
      SmallVector<int64_t> stop;
      stop.reserve(rank);
      // A dynamic dim uses INT64_MAX, which slice's numpy semantics clamp to
      // the runtime size.
      for (int64_t i = 0; i < rank; ++i) {
        int64_t dim = inputType.getIntDim(i);
        stop.push_back(mlir::ShapedType::isDynamic(dim)
                           ? std::numeric_limits<int64_t>::max()
                           : dim);
      }
      start[axis] = k;
      stop[axis] = k + 1;
      Value startVal = rewriter.createHostConstant(loc, start);
      Value stopVal = rewriter.createHostConstant(loc, stop);
      Value slice = rewriter
                        .create<MO::SliceOp>(loc, sliceType, input, startVal,
                                             stopVal, stepVal)
                        .getResult();
      acc = k == 0 ? slice
                   : rewriter.create<MO::AddOp>(loc, sliceType, acc, slice)
                         .getResult();
    }

    rewriter.replaceOp(op, acc);
    return mlir::success();
  }
};

static std::string noKernelMessage(StringRef name, DeviceRefAttr device) {
  std::string msg;
  llvm::raw_string_ostream os(msg);
  os << "no kernel for '" << name << "' resolves on " << device;
  return msg;
}

static LogicalResult validate2DTranspose(Value perm) {
  std::optional<SmallVector<int64_t>> maybePerm =
      MO::tryGetConstantIntVector(cast<MO::TensorValue>(perm));

  if (!maybePerm.has_value())
    return failure();

  SmallVector<int64_t> &permValues = maybePerm.value();

  if (permValues[0] != 1 || permValues[1] != 0)
    return failure();
  return success();
}

struct MatmulConstBPattern
    : public MO::DeviceAwareRewritePattern<OpRewritePattern, MO::MatmulOp> {
  DeviceRefAttr targetDevice;
  MatmulConstBPattern(MLIRContext *ctx, PackParamCache &cache,
                      DeviceRefAttr targetDevice)
      : DeviceAwareRewritePattern(ctx, 3), targetDevice(targetDevice),
        cache(cache) {}

  LogicalResult
  deviceAwareMatchAndRewrite(MO::MatmulOp op,
                             MO::DeviceAwareRewriter &rewriter) const override {
    DeviceRefAttr device = getTargetDevice(op, targetDevice);
    // Prepacking makes layouts for the host's matmul and conv kernels.
    // TODO(#25114): Support outside of host.
    if (device && !isHostPlaced(device))
      return rewriter.notifyMatchFailure(
          op, "packing is only supported on the host device");

    Value input = op.getInputA();
    Value weight, perm;
    Operation *transpose = nullptr;

    if (isMatmulSmall(op))
      return rewriter.notifyMatchFailure(op, "Matmul is too small");

    auto weightP = m_MOMatrix(m_Any(&weight));
    auto weightTransP =
        m_Op<MO::TransposeOp>(&transpose, weightP, m_MOVector(m_Any(&perm)));
    if (!m_Optional(weightTransP, weightP).match(op.getInputB()))
      return rewriter.notifyMatchFailure(op, "Pattern failed to match.");

    MO::TensorType weightsType = cast<MO::TensorType>(weight.getType());
    MO::LayoutAttr weightsLayout = op.getInputB().getType().getLayoutAttr();
    if (!weightsLayout)
      return rewriter.notifyMatchFailure(op, "weights have no layout");
    if (weightsLayout.getFormat() == "KNkni")
      return rewriter.notifyMatchFailure(op, "Matmul is already packed");

    if (weightsLayout.getFormat() == "NK")
      return rewriter.notifyMatchFailure(op,
                                         "Transposed op has already been run");

    // TODO(KERN-1160): This can change back to MO::ConstantLike after the
    // kernel crash described in this ticket has been resolved.
    if (!input ||
        !dataflowGraphFoldsToConstants<MO::ConstantOp, MO::ChainCreateOp>(
            weight.getDefiningOp()))
      return rewriter.notifyMatchFailure(op, "Need to solve KERN-1160.");

    if (transpose) {
      if (!perm || validate2DTranspose(perm).failed())
        return rewriter.notifyMatchFailure(op, "invalid transpose");
    }

    if (!rewriter.addOps({transpose})) {
      return rewriter.notifyMatchFailure(
          op, "matched ops have inconsistent devices");
    }

    if (!rewriter.deviceAnnots.isConsistentWith(getHostDevice(op))) {
      // TODO(#25114): Support outside of host.
      return rewriter.notifyMatchFailure(
          op, "packing is only supported on the host device");
    }

    // TODO once we have layout inference across transpose op, we can remove
    // this check and layout annotation; or we might remove this `transpose`
    // flag from the packing shape function altogether.
    // TODO in order to recover the transpose in a `reshape(transpose(weight))`,
    // we'll need to sink transpose through reshape, but we'll punt on that
    // since (1). this sequence of computations will be hoisted in MGP anyway so
    // we don't gain anything, and (2). the transpose checking here might be
    // replaced by more general view fusion into matmul.
    if (transpose) {
      if (!weight.hasOneUse())
        return rewriter.notifyMatchFailure(
            op, "pre-transposed weights have multiple uses");
      auto preTranspWeightsLayout = rewriter.getAttr<MO::LayoutAttr>("NK");
      weight.setType(weightsType.cloneWith(preTranspWeightsLayout));
    }

    MO::TensorType inputType = op.getInputA().getType();
    MO::TensorType resultType = op.getType();
    auto graphOp = op->getParentOfType<MO::GraphOp>();
    Value packedWeights =
        lowerMatmulPackingFunc(op->getLoc(), rewriter, graphOp, cache, weight,
                               inputType, resultType, transpose);

    rewriter.modifyOpInPlace(op, [&] { op.setOperand(1, packedWeights); });

    return mlir::success();
  }

private:
  PackParamCache &cache;
};

// Detects a matmul with a `mo.matmul(A, transpose(B))` pattern and replaces it
// with a single operation `mo.matmul(A, B, transpose_B=true)`. A constant `B`
// on an accelerator that turns `k_major_matmul_weights` off keeps its
// transpose, so the weight is stored as `[K, N]`.
struct MatmulTranspBPattern
    : public MO::DeviceAwareRewritePattern<OpRewritePattern, MO::MatmulOp> {
  DeviceRefAttr targetDevice;
  MatmulTranspBPattern(MLIRContext *ctx, DeviceRefAttr targetDevice)
      : DeviceAwareRewritePattern(ctx, 2), targetDevice(targetDevice) {}

  LogicalResult
  deviceAwareMatchAndRewrite(MO::MatmulOp op,
                             MO::DeviceAwareRewriter &rewriter) const override {
    Value input, weight, perm;

    auto weightTransP = m_Op<MO::TransposeOp>(rewriter.pushOp(), m_Any(&weight),
                                              m_MOVector(m_Any(&perm)));
    if (!m_Op<MO::MatmulOp>(
             m_Any(&input),
             m_Optional(m_Op<MO::RebindOp>(rewriter.pushOp(), weightTransP),
                        weightTransP))
             .match(op))
      return rewriter.notifyMatchFailure(op, "failed to match pattern");

    if (!input || !weight || !perm)
      return rewriter.notifyMatchFailure(op, "null input value");
    if (validate2DTranspose(perm).failed())
      return rewriter.notifyMatchFailure(op, "invalid transpose");

    MO::LayoutAttr weightLayout = op.getInputB().getType().getLayoutAttr();
    if (!weightLayout)
      return rewriter.notifyMatchFailure(op, "weights have no layout");
    if (weightLayout.getFormat() == "NK")
      return rewriter.notifyMatchFailure(op, "Matmul is already transposed");

    if (weightLayout.getFormat() == "KNkni")
      return rewriter.notifyMatchFailure(
          op, "The packed optimization has been run already");

    // A constant `B`'s transpose is lifted into the init block and runs once.
    // A computed `B` would be transposed on every execution, so it folds on
    // every device.
    DeviceRefAttr device = getTargetDevice(op, targetDevice);
    if (Operation *weightDefOp = weight.getDefiningOp();
        device && !isHostPlaced(device) && weightDefOp &&
        !MO::DeviceInfoMapping(op->getParentOfType<ModuleOp>())
             .get(device)
             .getKMajorMatmulWeights() &&
        dataflowGraphFoldsToConstants<MO::ConstantLike, MO::ChainCreateOp>(
            weightDefOp))
      return rewriter.notifyMatchFailure(
          op, "the device keeps constant weights as [K, N]");

    MO::TensorType weightType = cast<MO::TensorType>(weight.getType());
    auto preTranspWeightLayout = rewriter.getAttr<MO::LayoutAttr>("NK");

    if (!rewriter.addOps()) {
      return rewriter.notifyMatchFailure(
          op, "matched ops have inconsistent devices");
    }

    // TODO once we have layout inference across transpose op, we can remove
    // this layout annotation.
    auto rebWeight = rewriter.create<MO::RebindOp>(
        op.getLoc(), weightType.cloneWith(preTranspWeightLayout), weight);
    rewriter.modifyOpInPlace(op, [&] {
      op.setOperand(1, rebWeight);
      op.setTransposeB(true);
    });

    return mlir::success();
  }
};

// Rewrites `matmul(A, B)` with constant B into
// `matmul(A, transpose(B), transpose_b=true)`, expecting constant-folding to
// materialize transpose(B). Unlike `MatmulTranspBPattern`, this forces regular
// matmuls into the transposed form. It fires only where every user runs on an
// accelerator whose `#M.device_info` keeps `k_major_matmul_weights` on.
struct ForceMatmulTransposeBForGPU
    : public MO::DeviceAwareRewritePattern<OpRewritePattern, MO::MatmulOp> {
  DeviceRefAttr targetDevice;
  ForceMatmulTransposeBForGPU(MLIRContext *ctx, DeviceRefAttr targetDevice)
      : DeviceAwareRewritePattern(ctx, 2), targetDevice(targetDevice) {}

  LogicalResult
  deviceAwareMatchAndRewrite(MO::MatmulOp matmul,
                             MO::DeviceAwareRewriter &rewriter) const override {
    TensorValue weights = matmul.getInputB();
    Operation *weightProducer = weights.getDefiningOp();

    DeviceRefAttr defaultDevice = getTargetDevice(matmul, targetDevice);

    MO::LayoutAttr weightsLayout = weights.getType().getLayoutAttr();
    if (!weightsLayout || weightsLayout.getFormat() != "KN")
      return rewriter.notifyMatchFailure(
          matmul, "Matmul use of weights is not annotated with the "
                  "expected default layout.");

    if (!dependsOnNoAliasConstantLikesOnly(weightProducer))
      return rewriter.notifyMatchFailure(
          matmul, "Weights do not only depend on constants");

    MO::DeviceInfoMapping deviceInfos(matmul->getParentOfType<ModuleOp>());
    // Check all uses are as weights in the matmuls
    for (Operation *user : weights.getUsers()) {
      auto matmulUser = dyn_cast<MatmulOp>(user);
      if (!matmulUser)
        return rewriter.notifyMatchFailure(
            matmul, "Not all users of the weight are matmuls!");

      if (matmulUser.getInputB() != weights ||
          matmulUser.getInputA() == weights)
        return rewriter.notifyMatchFailure(
            matmulUser,
            "Matmul user does not exclusively use weight as `B` tensor.");

      DeviceRefAttr device = matmulUser.getExecutionDevice();
      if (!device)
        device = defaultDevice;
      if (!device || isHostPlaced(device) ||
          !deviceInfos.get(device).getKMajorMatmulWeights())
        return rewriter.notifyMatchFailure(
            matmulUser, "the device does not take K-major constant weights");
    }

    rewriter.setInsertionPointAfter(weightProducer);
    LayoutAttr matmulWeightsLayout = LayoutAttr::get(getContext(), "NK");

    // Assumed to be folded by constant-folding.
    auto oldShape = weights.getType().getShape().getValues();
    SmallVector<TypedAttr> newShape = {oldShape[1], oldShape[0]};
    auto newTransposeTy =
        weights.getType().cloneWith(newShape).cloneWith(matmulWeightsLayout);
    auto perm = rewriter.createHostConstant(weights.getLoc(),
                                            SmallVector<int64_t>{1, 0});
    auto transposedWeights = rewriter.create<MO::TransposeOp>(
        weights.getLoc(), newTransposeTy, weights, perm);

    rewriter.replaceAllUsesExcept(weights, transposedWeights,
                                  transposedWeights);
    return success();
  }
};

struct BatchMatmulAdjBPattern
    : public MO::DeviceAwareRewritePattern<OpRewritePattern,
                                           MO::BatchMatmulOp> {
  BatchMatmulAdjBPattern(MLIRContext *ctx)
      : DeviceAwareRewritePattern(ctx, 2) {}

  LogicalResult
  deviceAwareMatchAndRewrite(MO::BatchMatmulOp op,
                             MO::DeviceAwareRewriter &rewriter) const override {
    Value input, weight, perm;

    if (isBMMSmall(op))
      return rewriter.notifyMatchFailure(op, "BatchedMatmul is too small");

    // The rewrite sets transpose_b instead of flipping it, so folding a second
    // transpose (for example, one behind a rebind) would drop it.
    if (op.getTransposeB())
      return rewriter.notifyMatchFailure(op, "transpose_b is already set");

    auto weightTransP = m_Op<MO::TransposeOp>(rewriter.pushOp(), m_Any(&weight),
                                              m_MOVector(m_Any(&perm)));
    if (!m_Op<MO::BatchMatmulOp>(
             m_Any(&input),
             m_Optional(m_Op<MO::RebindOp>(rewriter.pushOp(), weightTransP),
                        weightTransP))
             .match(op))
      return rewriter.notifyMatchFailure(op, "failed to match pattern");

    if (!input || !weight || !perm)
      return rewriter.notifyMatchFailure(op, "null input value");

    std::optional<SmallVector<int64_t>> maybePerm =
        MO::tryGetConstantIntVector(cast<MO::TensorValue>(perm));

    if (!maybePerm.has_value())
      return rewriter.notifyMatchFailure(op, "perm not constant");

    SmallVector<int64_t> &permValues = maybePerm.value();

    int64_t rank = permValues.size();

    if (permValues[rank - 1] != rank - 2 || permValues[rank - 2] != rank - 1)
      return rewriter.notifyMatchFailure(op, "perm not adjoint");

    for (int64_t i = 0, e = rank - 2; i < e; ++i)
      if (permValues[i] != i)
        return rewriter.notifyMatchFailure(op, "perm not adjoint");

    if (!rewriter.addOps()) {
      return rewriter.notifyMatchFailure(
          op, "matched ops have inconsistent devices");
    }

    rewriter.modifyOpInPlace(op, [&] {
      op.setOperand(1, weight);
      op.setTransposeBAttr(rewriter.getBoolAttr(true));
    });

    return mlir::success();
  }
};

struct ConcatZeroAxisPattern
    : public MO::DeviceAwareRewritePattern<OpRewritePattern, MO::ConcatOp> {
  ConcatZeroAxisPattern(MLIRContext *ctx) : DeviceAwareRewritePattern(ctx, 2) {}

  LogicalResult
  deviceAwareMatchAndRewrite(MO::ConcatOp concat,
                             MO::DeviceAwareRewriter &rewriter) const override {
    // Matched manually; the matchers don't support variadic inputs.
    if (concat.getAxisAttr().getInt() != 0)
      return rewriter.notifyMatchFailure(concat, "axis not constant 0");

    Block *concatBlock = concat.getResult().getParentBlock();
    DenseSet<Value> uniqueInputs;

    auto graphOp = concat->getParentOfType<GraphOp>();
    DeviceRefAttr defaultDevice =
        getTargetDevice(concat, getHostDevice(graphOp));
    auto getDevice = [&](TensorType ty) {
      auto maybeDev = ty.getDeviceRef();
      return maybeDev ? maybeDev : defaultDevice;
    };

    // We need all devices to be the same.
    DeviceRefAttr targetDevice =
        getDevice(cast<TensorType>(concat.getInputs()[0].getType()));
    for (Value input : concat.getInputs()) {
      TensorType tensorTy = cast<TensorType>(input.getType());
      if (getDevice(tensorTy) != targetDevice) {
        return rewriter.notifyMatchFailure(
            concat, "Not all inputs are on same device.");
      }
      Location inputLoc = input.getLoc();
      // This ensures we don't generate a slow `MGP::BufferConcatOp` that won't
      // be optimized away by `MGP::ConcatInPlacePass`.
      auto [_, inserted] = uniqueInputs.insert(input);
      if (!inserted)
        return rewriter.notifyMatchFailure(inputLoc, "duplicated input value");

      if (input.getParentBlock() != concatBlock) {
        return rewriter.notifyMatchFailure(
            inputLoc, "concat in a different block than inputs");
      }
      // ensure inputs aren't constant or used anywhere else
      if (mlir::Operation *iop = input.getDefiningOp()) {
        if (isa<MO::ConstantOp>(iop))
          return rewriter.notifyMatchFailure(iop, "is constant");
        if (isa<MO::ConcatOp>(iop) || isa<MOGG::ConcatOp>(iop)) {
          return rewriter.notifyMatchFailure(
              iop, "don't currently support nesting in-place concats");
        }
      } else {
        return rewriter.notifyMatchFailure(input.getLoc(),
                                           "input is a block argument");
      }
    }

    rewriter.replaceOpWithNewOp<MOGG::ConcatOp>(
        concat,
        /*outputTypes=*/concat->getResultTypes(),
        /*inputOperands=*/concat.getInputs());

    return mlir::success();
  }
};

struct ConvConstFilterPattern
    : public MO::DeviceAwareRewritePattern<OpRewritePattern, MO::ConvOp> {
  DeviceRefAttr targetDevice;
  ConvConstFilterPattern(MLIRContext *ctx, DeviceRefAttr targetDevice)
      : DeviceAwareRewritePattern(ctx, 3), targetDevice(targetDevice) {}

  LogicalResult
  deviceAwareMatchAndRewrite(MO::ConvOp op,
                             MO::DeviceAwareRewriter &rewriter) const override {
    DeviceRefAttr device = op.getInput().getType().getDeviceRef();
    if (!device)
      device = getTargetDevice(op, targetDevice);
    // Prepacking makes layouts for the host's matmul and conv kernels.
    // TODO(#25114): Support outside of host.
    if (device && !isHostPlaced(device))
      return rewriter.notifyMatchFailure(
          op, "packing is only supported on the host device");

    MLIRContext *ctx = op.getContext();
    Location loc = op.getLoc();
    MO::TensorValue filter = op.getFilter();
    MO::TensorType filterType = filter.getType();
    MO::LayoutAttr filterLayout = filterType.getLayoutAttr();
    if (!filterLayout)
      return rewriter.notifyMatchFailure(op, "filter has no layout");

    if (llvm::is_contained({"FQRSCf", "FRSCf"}, filterLayout.getFormat()))
      return rewriter.notifyMatchFailure(op, "filter is already packed");

    auto maybeNumGroups = MO::tryGetConstantInt(op.getNumGroups());
    if (!maybeNumGroups) {
      return rewriter.notifyMatchFailure(
          op, "currently only pack constant num_groups");
    }

    bool filterIsConstant =
        dependsOnNoAliasConstantLikesOnly(filter.getDefiningOp());
    if (!filterIsConstant && *maybeNumGroups <= 1)
      return rewriter.notifyMatchFailure(
          op, "could pack this non-constant filter, but for num_groups <= 1 "
              "it isn't worth the runtime repack cost");

    if (!rewriter.deviceAnnots.isConsistentWith(getHostDevice(op))) {
      // TODO(#25114): Support outside of host.
      return rewriter.notifyMatchFailure(
          op, "packing is only supported on the host device");
    }

    // For FCRS/FCQRS filters, insert a transpose to RSCF/QRSCF first.
    // The transpose on a constant will be folded by constant folding.
    // This avoids needing a separate FCRS packing kernel.
    bool isFCRS = (filterLayout.getFormat() == "FCRS" ||
                   filterLayout.getFormat() == "FCQRS");
    if (isFCRS) {
      size_t rank = filterType.getRank();
      // FCRS [F,C,R,S] -> RSCF [R,S,C,F]: perm = [2,3,1,0]
      // FCQRS [F,C,Q,R,S] -> QRSCF [Q,R,S,C,F]: perm = [2,3,4,1,0]
      SmallVector<int64_t> perm;
      for (size_t i = 2; i < rank; ++i)
        perm.push_back(i);
      perm.push_back(1);
      perm.push_back(0);

      auto permConstant = rewriter.createHostConstant(loc, perm);

      SmallVector<TypedAttr> rscfDims;
      for (auto idx : perm)
        rscfDims.push_back(filterType.getShape().getValues()[idx]);
      auto rscfShapeAttr =
          MOSH::ShapeAttr::get(rscfDims, rewriter.getType<MOSH::ShapeType>());

      StringRef rscfLayoutStr = (rank == 4) ? "RSCF" : "QRSCF";
      auto rscfLayout = rewriter.getAttr<MO::LayoutAttr>(rscfLayoutStr);
      auto rscfType = filterType.cloneWith(rscfShapeAttr).cloneWith(rscfLayout);

      filter =
          rewriter.create<MO::TransposeOp>(loc, rscfType, filter, permConstant);
      filterType = filter.getType();
      filterLayout = filterType.getLayoutAttr();
    }

    auto graphOp = op->getParentOfType<MO::GraphOp>();

    size_t filterRank = filterType.getRank();

    if (filterRank != 4 && filterRank != 5)
      return rewriter.notifyMatchFailure(
          op, "Conv filter packing is currently only supported "
              "for 2D and 3D filters");

    StringRef packedLayoutStr = [filterRank]() {
      switch (filterRank) {
      case 4:
        return "FRSCf";
      case 5:
        return "FQRSCf";
      default:
        llvm_unreachable(
            "Only 2D and 3D convolutions are supported for packing");
      }
    }();

    SmallVector<KGEN::ParamDeclAttr> paramDecls;
    for (char c : packedLayoutStr)
      paramDecls.push_back(graphOp.getNewDimParam(Twine(c)));

    auto paramDeclsAttr = KGEN::ParamDeclArrayAttr::get(ctx, paramDecls);

    // `mogg.call` passes `kgenParams` to the KGEN function as parameters, which
    // is how `num_groups` reaches the packing kernels.
    int64_t numGroups = *maybeNumGroups;
    auto numGroupsAttr =
        rewriter.getNamedAttr("num_groups", rewriter.getIndexAttr(numGroups));
    SmallVector<NamedAttribute> namedParams{numGroupsAttr};
    DictionaryAttr kernelKgenParams = rewriter.getDictionaryAttr(namedParams);

    // Pass input, filter, and output shape to `pack_conv_filter_shape`.
    MO::TensorValue input = op.getFilter();
    MO::TensorType inputType = input.getType();
    MO::TensorType outputType = op.getType();
    namedParams.push_back(rewriter.getNamedAttr(
        "input_shape", rewriter.getI64VectorAttr(inputType.getIntDims())));
    namedParams.push_back(rewriter.getNamedAttr(
        "filter_shape", rewriter.getI64VectorAttr(filterType.getIntDims())));
    namedParams.push_back(rewriter.getNamedAttr(
        "output_shape", rewriter.getI64VectorAttr(outputType.getIntDims())));

    auto getMaybeStaticI64VectorAttr = [&](MO::TensorValue val) {
      if (auto maybeVal = MO::tryGetConstantIntVector(val)) {
        return rewriter.getI64VectorAttr(maybeVal.value());
      } else {
        SmallVector<int64_t> dynamicDims;
        MO::TensorType valType = val.getType();

        if (valType.hasStaticShape())
          dynamicDims.insert(dynamicDims.end(), *valType.getNumElements(),
                             mlir::ShapedType::kDynamic);
        else
          dynamicDims.push_back(mlir::ShapedType::kDynamic);

        return rewriter.getI64VectorAttr(dynamicDims);
      }
    };

    // Pass convolution attributes to `pack_conv_filter_shape`.
    namedParams.push_back(rewriter.getNamedAttr(
        "strides", getMaybeStaticI64VectorAttr(op.getStrides())));
    namedParams.push_back(rewriter.getNamedAttr(
        "dilations", getMaybeStaticI64VectorAttr(op.getDilations())));
    namedParams.push_back(rewriter.getNamedAttr(
        "paddings", getMaybeStaticI64VectorAttr(op.getPaddings())));

    DictionaryAttr shapeFuncKgenParams =
        rewriter.getDictionaryAttr(namedParams);

    // Invoke the pack filter fallback shape function.
    // TODO(#18770) Find a better registration mechanism.
    rewriter.create<MO::InvokeShapeFuncOp>(
        loc, SmallVector<Value>{filter}, "pack_conv_filter_shape",
        paramDeclsAttr, shapeFuncKgenParams, ArrayAttr{});

    // Construct type (new shape and layout) for the packed filter.
    SmallVector<TypedAttr> outputParams;
    for (KGEN::ParamDeclAttr outputParamDecl : paramDecls)
      outputParams.push_back(KGEN::ParamDeclRefAttr::get(outputParamDecl));
    auto moshShapeTy = MOSH::ShapeType::get(ctx);
    auto shapeAttr = MOSH::ShapeAttr::get(outputParams, moshShapeTy);
    auto packedFilterLayout = rewriter.getAttr<MO::LayoutAttr>(packedLayoutStr);
    auto packedFilterType =
        filterType.cloneWith(shapeAttr).cloneWith(packedFilterLayout);

    auto packedFilter = rewriter.create<MO::LayoutTransformOp>(
        loc, /*outputTypes=*/packedFilterType, filter, kernelKgenParams);
    rewriter.modifyOpInPlace(op, [&] { op.setOperand(1, packedFilter); });
    return mlir::success();
  }
};

struct ConvTransposeConstFilterPattern
    : public MO::DeviceAwareRewritePattern<OpRewritePattern,
                                           MO::ConvTransposeOp> {
  ConvTransposeConstFilterPattern(MLIRContext *ctx)
      : DeviceAwareRewritePattern(ctx, 3) {}

  LogicalResult
  deviceAwareMatchAndRewrite(MO::ConvTransposeOp op,
                             MO::DeviceAwareRewriter &rewriter) const override {
    MLIRContext *ctx = op.getContext();
    Location loc = op.getLoc();
    MO::TensorValue filter = op.getFilter();
    MO::TensorType filterType = filter.getType();
    MO::LayoutAttr filterLayout = filterType.getLayoutAttr();
    if (!filterLayout)
      return rewriter.notifyMatchFailure(op, "filter has no layout");

    if (llvm::is_contained({"FQRSCf", "FRSCf"}, filterLayout.getFormat()))
      return rewriter.notifyMatchFailure(op, "filter is already packed");

    if (!dependsOnNoAliasConstantLikesOnly(filter.getDefiningOp()))
      return rewriter.notifyMatchFailure(op, "filter isn't constant");

    if (!rewriter.deviceAnnots.isConsistentWith(getHostDevice(op))) {
      // TODO(#25114): Support outside of host.
      return rewriter.notifyMatchFailure(
          op, "packing is only supported on the host device");
    }

    if (filterLayout.getFormat() == "CFRS")
      return rewriter.notifyMatchFailure(op,
                                         "Packing CFRS format isn't supported");

    auto graphOp = op->getParentOfType<MO::GraphOp>();

    size_t filterRank = filterType.getRank();

    if (filterRank != 4 && filterRank != 5)
      return rewriter.notifyMatchFailure(
          op, "ConvTranspose filter packing is currently only supported "
              "for 2D and 3D filters");

    StringRef packedLayoutStr = [filterRank]() {
      switch (filterRank) {
      case 4:
        return "FRSCf";
      case 5:
        return "FQRSCf";
      default:
        llvm_unreachable(
            "Only 2D and 3D conv transposes are supported for packing");
      }
    }();

    SmallVector<KGEN::ParamDeclAttr> paramDecls;
    for (char c : packedLayoutStr)
      paramDecls.push_back(graphOp.getNewDimParam(Twine(c)));

    auto paramDeclsAttr = KGEN::ParamDeclArrayAttr::get(ctx, paramDecls);

    // Invoke the pack filter fallback shape function.
    // TODO(#18770) Find a better registration mechanism.
    rewriter.create<MO::InvokeShapeFuncOp>(
        loc, SmallVector<Value>{filter}, "pack_conv_transpose_filter_shape",
        paramDeclsAttr, mlir::DictionaryAttr{}, mlir::ArrayAttr{});

    // Construct type (new shape and layout) for the packed filter.
    SmallVector<TypedAttr> outputParams;
    for (KGEN::ParamDeclAttr outputParamDecl : paramDecls)
      outputParams.push_back(KGEN::ParamDeclRefAttr::get(outputParamDecl));
    auto moshShapeTy = MOSH::ShapeType::get(ctx);
    auto shapeAttr = MOSH::ShapeAttr::get(outputParams, moshShapeTy);
    auto packedFilterLayout = rewriter.getAttr<MO::LayoutAttr>(packedLayoutStr);
    auto packedFilterType =
        filterType.cloneWith(shapeAttr).cloneWith(packedFilterLayout);

    auto packedFilter = rewriter.create<MO::LayoutTransformOp>(
        loc, /*outputTypes=*/packedFilterType, filter,
        MO::LayoutTransformOp::Properties{});
    rewriter.modifyOpInPlace(op, [&] { op.setOperand(1, packedFilter); });
    return mlir::success();
  }
};

struct SplitZeroAxisPattern
    : public MO::DeviceAwareRewritePattern<OpRewritePattern, MO::SplitOp> {
  SplitZeroAxisPattern(MLIRContext *ctx) : DeviceAwareRewritePattern(ctx, 2) {}

  LogicalResult
  deviceAwareMatchAndRewrite(MO::SplitOp op,
                             MO::DeviceAwareRewriter &rewriter) const override {
    int64_t axis = op.getAxisAttr().getInt();
    if (axis != 0)
      return rewriter.notifyMatchFailure(op, "axis not 0");

    if (op.getInput().getDefiningOp<MO::ConstantOp>())
      return rewriter.notifyMatchFailure(op, "input is a constant");

    if (!rewriter.deviceAnnots.isConsistentWith(getHostDevice(op))) {
      // TODO(#25626): Support outside of host.
      return rewriter.notifyMatchFailure(
          op, "split optimizations only supported on host");
    }

    rewriter.replaceOpWithNewOp<MOGG::SplitOp>(
        op,
        /*outputTypes=*/op->getResultTypes(),
        /*input=*/op.getInput());

    return mlir::success();
  }
};

// Fuses the pre-norm boundary `rms_norm(add(a, b))` into one
// `mo.composite.rms_norm_residual_add`, emitting both the normalized output and
// the `a + b` intermediate so the carried residual needs no separate add. The
// double-norm topology `rms_norm(rms_norm(x) + r)` is left to MAP fusion,
// which makes it one rowwise kernel. Fuses only where a kernel for the
// composite resolves on the norm's device: a composite with no kernel can't
// lower.
struct RMSNormResidualAddPattern
    : public MO::DeviceAwareRewritePattern<OpRewritePattern,
                                           MO::Composite::ReduceRMSNormOp> {
  const MOGG::MojoRegistry &registry;
  RMSNormResidualAddPattern(MLIRContext *ctx,
                            const MOGG::MojoRegistry &registry)
      : DeviceAwareRewritePattern(ctx, 2), registry(registry) {}

  LogicalResult
  deviceAwareMatchAndRewrite(MO::Composite::ReduceRMSNormOp op,
                             MO::DeviceAwareRewriter &rewriter) const override {
    auto addOp = op.getInput().getDefiningOp<MO::AddOp>();
    if (!addOp)
      return rewriter.notifyMatchFailure(
          op, "rms_norm input not from an add operation");
    if (addOp.getOperands().size() != 2)
      return rewriter.notifyMatchFailure(op,
                                         "add operation expects 2 operands");

    Value lhs = addOp.getOperand(0);
    Value rhs = addOp.getOperand(1);
    if (lhs.getDefiningOp<MO::Composite::ReduceRMSNormOp>() ||
        rhs.getDefiningOp<MO::Composite::ReduceRMSNormOp>())
      return rewriter.notifyMatchFailure(op,
                                         "double-norm topology fused by MAP");

    if (!registry.resolvesKernel(
            MO::Composite::RMSNormResidualAddOp::getOperationName(),
            MOGG::MojoRegistry::getDeviceRefForOp(op)))
      return rewriter.notifyMatchFailure(op, "no fused kernel for this device");

    if (!rewriter.addOps({addOp}))
      return rewriter.notifyMatchFailure(
          op, "matched ops have inconsistent devices");

    Value gamma = op.getWeight();
    ElementsAttr eps = op.getEpsilon();
    ElementsAttr weightOffset = op.getWeightOffset();
    BoolAttr multiplyBeforeCast = op.getMultiplyBeforeCastAttr();

    // The fused op returns [output, intermediate] where
    //   intermediate = a + b
    //   output       = rms_norm(intermediate, gamma, eps, weight_offset)
    auto fusedOp = rewriter.create<MO::Composite::RMSNormResidualAddOp>(
        op.getLoc(), op.getResult().getType(), addOp.getResult().getType(), lhs,
        rhs, gamma, eps, weightOffset, multiplyBeforeCast.getValue());

    // The add's other consumers (the carried residual) take the intermediate.
    rewriter.replaceOp(op, fusedOp.getOutput());
    rewriter.replaceAllUsesWith(addOp.getResult(), fusedOp.getIntermediate());

    return mlir::success();
  }
};

struct RMSNormFusedQuantizeDynamicScaledFP8Pattern
    : public MO::DeviceAwareRewritePattern<
          OpRewritePattern, MO::Composite::QuantizeDynamicScaledFP8Op> {
  RMSNormFusedQuantizeDynamicScaledFP8Pattern(MLIRContext *ctx)
      : DeviceAwareRewritePattern(ctx, 3) {}

  LogicalResult
  deviceAwareMatchAndRewrite(MO::Composite::QuantizeDynamicScaledFP8Op op,
                             MO::DeviceAwareRewriter &rewriter) const override {
    TensorValue input = cast<TensorValue>(op.getInput());
    if (!input.hasOneUse())
      return rewriter.notifyMatchFailure(op, "input has multiple uses");

    auto rmsNormOp = input.getDefiningOp<MO::Composite::ReduceRMSNormOp>();
    if (!rmsNormOp)
      return rewriter.notifyMatchFailure(op, "input not a rms_norm operation");

    // The fused kernel derives the scale itself and has no amax floor.
    if (op.getAmaxFloor())
      return rewriter.notifyMatchFailure(op, "amax_floor is set");
    TensorType inputTy = input.getType();
    int64_t groupSize = op.getGroupSizeOrPerToken().getSExtValue();
    if (groupSize != -1 && groupSize != inputTy.getIntDim(1))
      return rewriter.notifyMatchFailure(op, "tokenwise quantization required");

    if (!rmsNormOp.getMultiplyBeforeCast())
      return rewriter.notifyMatchFailure(op, "multiply_before_cast required");

    rewriter.replaceOpWithNewOp<
        MO::Composite::RMSNormFusedQuantizeDynamicScaledFP8Op>(
        op, op.getResultTypes(), rmsNormOp.getInput(), rmsNormOp.getWeight(),
        op.getScaleUb(), rmsNormOp.getEpsilonAttr(),
        rmsNormOp.getWeightOffsetAttr());

    return mlir::success();
  }
};

//===----------------------------------------------------------------------===//
// Helpers for the distributed and bundled allreduce-add-rms_norm-quant-fp8
// matchers.
//===----------------------------------------------------------------------===//

/// Finds an `mo.add` consumer of `val` that uses `val` on the RHS.  On success,
/// populates `residualOp` with the add op and `residualValue` with its LHS
/// operand (the "residual" side).  The RHS-only match avoids picking the wrong
/// operand when both inputs come from the same allreduce.
static bool matchResidualOp(Value val, MO::AddOp &residualOp,
                            Value &residualValue) {
  for (Operation *user : val.getUsers()) {
    auto addOp = dyn_cast<MO::AddOp>(user);
    // TODO: Matching only the RHS is brittle; it should go away with
    // mo.parallel.
    if (!addOp || addOp.getRhsInput() != val)
      continue;
    residualValue = addOp.getLhsInput();
    residualOp = addOp;
    return true;
  }
  return false;
}

/// Finds an `mo.composite.reduce.rms_norm` consumer of `val` and returns it via
/// `rmsNormOp`.
static bool matchRMSNormOp(Value val,
                           MO::Composite::ReduceRMSNormOp &rmsNormOp) {
  for (Operation *user : val.getUsers()) {
    auto op = dyn_cast<MO::Composite::ReduceRMSNormOp>(user);
    if (!op)
      continue;
    rmsNormOp = op;
    return true;
  }
  return false;
}

/// Finds an `mo.composite.quantize_dynamic_scaled_fp8` consumer of `val`.
static bool
matchQuantizeOp(Value val,
                MO::Composite::QuantizeDynamicScaledFP8Op &quantizeOp) {
  for (Operation *user : val.getUsers()) {
    if (auto op = dyn_cast<MO::Composite::QuantizeDynamicScaledFP8Op>(user)) {
      quantizeOp = op;
      return true;
    }
  }
  return false;
}

/// Returns whether the norm's result has the input's dtype, which is what lets
/// the composite write it: the kernel's epilogue is either the quantize (some
/// other dtype) or the norm itself.
static bool normMatchesInputDtype(MO::Composite::ReduceRMSNormOp rmsNormOp,
                                  TensorType inputTy) {
  auto normTy = dyn_cast<TensorType>(rmsNormOp.getResult().getType());
  return normTy && normTy.getDtype() == inputTy.getDtype();
}

/// Validates the fused `allreduce + add + rms_norm [+ quantize_fp8]` chain.
/// `inputTy` is the tensor type entering the add op (the allreduce output on
/// the relevant device); a null `quantizeOp` is the chain that stops at the
/// norm, which the kernel serves in the input dtype. `compositeName` is the op
/// the chain fuses into, which needs a kernel on the chain's device.
static bool
verifyFusedAllReducePath(TensorType inputTy, MO::AddOp residualOp,
                         MO::Composite::ReduceRMSNormOp rmsNormOp,
                         MO::Composite::QuantizeDynamicScaledFP8Op quantizeOp,
                         const MOGG::MojoRegistry &registry,
                         StringRef compositeName) {
  DeviceRefAttr device = inputTy.getDeviceRef();
  if (!device || !registry.resolvesKernel(compositeName, device))
    return false;
  // The fused kernel flattens to [rows, cols].
  size_t rank = inputTy.getRank();
  if (rank < 2)
    return false;
  if (quantizeOp) {
    if (quantizeOp.getInput() != rmsNormOp.getResult())
      return false;
    // The fused kernel derives the scale itself and has no amax floor, so a
    // quantize op that asks for one must stay unfused.
    if (quantizeOp.getAmaxFloor())
      return false;
    // The fused kernel writes one scale a row, so only a per-token quantize
    // folds: `-1`, or a group the width of the row. A narrower group stays
    // unfused.
    int64_t groupSize = quantizeOp.getGroupSizeOrPerToken().getSExtValue();
    if (groupSize != -1 && groupSize != inputTy.getIntDim(rank - 1))
      return false;
  } else {
    // out_dtype == in_dtype is what turns the kernel's quantize phases off.
    if (!normMatchesInputDtype(rmsNormOp, inputTy))
      return false;
  }
  if (rmsNormOp.getInput() != residualOp.getResult())
    return false;
  // The FP8 epilogue applies gamma in float32 before it quantizes, so only the
  // no-quantize chain can carry a cast-first norm.
  if (quantizeOp && !rmsNormOp.getMultiplyBeforeCast())
    return false;
  return true;
}

/// Stands in for the scale of a composite that does not quantize: the kernel
/// never writes it, but the variadic result groups must be the same size.
static TensorType makeUnwrittenScaleType(TensorType normTy) {
  SmallVector<TypedAttr> dims = llvm::to_vector(normTy.getDims());
  dims.back() = MOSH::ShapeAttr::getDim(normTy.getContext(), 1);
  return normTy.cloneWith(dims).cloneWith(DType::f32);
}

// Strips a broadcast/rebind chain off `v` and returns the value it broadcasts,
// if that value holds exactly one element. Returns null otherwise.
static Value getBroadcastScalarSource(Value v) {
  while (Operation *def = v.getDefiningOp()) {
    Value next =
        llvm::TypeSwitch<Operation *, Value>(def)
            .Case<MO::BroadcastToOp, MO::Static::BroadcastToOp, MO::RebindOp>(
                [](auto op) { return op.getInput(); })
            .Default(Value());
    if (!next)
      break;
    v = next;
  }
  auto ty = dyn_cast<MO::TensorType>(v.getType());
  if (!ty)
    return nullptr;
  int64_t elems = 1;
  for (int64_t d : ty.getIntDims()) {
    if (d == ShapedType::kDynamic)
      return nullptr;
    elems *= d;
  }
  return elems == 1 ? v : nullptr;
}

// The one user of `v`, or null unless `v` has exactly one user and it is an
// `OpT`. The fused op no longer materializes the value, so a second user would
// lose its input.
template <typename OpT>
static OpT getSoleUser(Value v) {
  OpT found;
  for (Operation *user : v.getUsers()) {
    auto typed = dyn_cast<OpT>(user);
    if (!typed || found)
      return nullptr;
    found = typed;
  }
  return found;
}

/// Reads the single scalar of a rank-0 float elements attribute, such as a
/// norm's epsilon or weight_offset, or nullopt if it holds no float.
static std::optional<APFloat> getConstantScalarFloat(ElementsAttr elements) {
  if (!elements || elements.getNumElements() != 1)
    return std::nullopt;
  auto values = elements.tryGetValues<Attribute>();
  if (!values)
    return std::nullopt;
  auto floatAttr = dyn_cast<FloatAttr>(*values->begin());
  if (!floatAttr)
    return std::nullopt;
  return floatAttr.getValue();
}

static std::optional<float> toFloat(std::optional<APFloat> value) {
  if (!value)
    return std::nullopt;
  return value->convertToFloat();
}

// Pulls an allreduce into the sandwich-norm boundary after it, scaled or not:
//
//   summed       = allreduce_sum(inputs)
//   intermediate = rms_norm(summed, gamma1) + residual
//   output       = rms_norm(intermediate, gamma2)                 -- unscaled
//   output       = rms_norm(intermediate * scale, gamma2)         -- scaled
//
// where `scale` is a one-element value broadcast to the activation's shape.
// One op carries every device's operands, so every device's chain has to
// match, in the same form, before any of it is rewritten.
struct FuseAllReduceRMSNormFusedResidualAddMatcher {
public:
  FuseAllReduceRMSNormFusedResidualAddMatcher(
      MO::AllReduceSumOp allReduceOp, const MOGG::MojoRegistry &registry,
      mlir::RewriterBase &rewriter)
      : allReduceOp(allReduceOp), registry(registry), rewriter(rewriter) {}

  /// Whether matching moved a producer above the collective.
  bool movedProducers() const { return moved; }

  bool apply() {
    unsigned devicesCount = allReduceOp.getOutputs().size();
    if (devicesCount == 0)
      return false;
    // The composite has no group concept, so a grouped allreduce must not
    // fuse.
    int64_t groupSize = allReduceOp.getGroupSizeAttr().getInt();
    if (groupSize != 0 && groupSize != static_cast<int64_t>(devicesCount))
      return false;
    for (Value out : allReduceOp.getOutputs())
      if (!cast<TensorValue>(out).getType().getDeviceRef())
        return false;
    // Matching can move operands above the collective, so it runs only where
    // a kernel for one of the two composites resolves.
    bool unscaledResolves = resolvesOnEveryDevice(
        MO::Composite::AllReduceRMSNormFusedResidualAddOp::getOperationName());
    bool scaledResolves = resolvesOnEveryDevice(
        MO::Composite::AllReduceRMSNormFusedScaledResidualAddOp::
            getOperationName());
    if (!unscaledResolves && !scaledResolves)
      return false;
    for (Value out : allReduceOp.getOutputs())
      if (!matchBoundary(cast<TensorValue>(out)))
        return false;
    if (outerNormOps.size() != devicesCount)
      return false;
    if (!(scaled ? scaledResolves : unscaledResolves))
      return false;

    rewriter.setInsertionPointAfter(allReduceOp);

    llvm::SmallVector<Type> outputTypes, outResidualTypes;
    llvm::SmallVector<Value> residualOperands, gamma1Operands, gamma2Operands,
        scaleOperands;
    for (Value out : allReduceOp.getOutputs()) {
      DeviceRefAttr device = cast<TensorValue>(out).getType().getDeviceRef();
      MO::Composite::ReduceRMSNormOp innerNorm = innerNormOps.at(device);
      MO::Composite::ReduceRMSNormOp outerNorm = outerNormOps.at(device);
      outputTypes.push_back(outerNorm.getResult().getType());
      outResidualTypes.push_back(getPreOuter(device).getType());
      residualOperands.push_back(residualValues.at(device));
      gamma1Operands.push_back(innerNorm.getWeight());
      gamma2Operands.push_back(outerNorm.getWeight());
      if (scaled)
        scaleOperands.push_back(scaleValues.at(device));
    }

    // Both composites have the results `output`, `outResidual` and
    // `outChain`, so the rewiring is shared.
    auto rewireAndErase = [&](Value outChain, ValueRange outResidual,
                              ValueRange output) {
      rewriter.replaceAllUsesWith(allReduceOp.getOutChain(), outChain);
      for (auto [i, out] : llvm::enumerate(allReduceOp.getOutputs())) {
        DeviceRefAttr device = cast<TensorValue>(out).getType().getDeviceRef();
        rewriter.replaceAllUsesExcept(getPreOuter(device), outResidual[i],
                                      outerNormOps.at(device));
        rewriter.replaceAllUsesWith(outerNormOps.at(device).getResult(),
                                    output[i]);
      }

      // The collective writes its signal buffers, so DCE would keep it and
      // run the allreduce twice. Erase innermost first, so each op is dead
      // when it goes.
      for (Value out : allReduceOp.getOutputs()) {
        DeviceRefAttr device = cast<TensorValue>(out).getType().getDeviceRef();
        rewriter.eraseOp(outerNormOps.at(device));
        if (scaled)
          rewriter.eraseOp(mulOps.at(device));
        rewriter.eraseOp(addOps.at(device));
        rewriter.eraseOp(innerNormOps.at(device));
      }
      rewriter.eraseOp(allReduceOp);
    };

    if (scaled) {
      auto fusedOp =
          MO::Composite::AllReduceRMSNormFusedScaledResidualAddOp::create(
              rewriter, allReduceOp.getLoc(),
              /*output=*/outputTypes,
              /*outResidual=*/outResidualTypes,
              /*outChain=*/allReduceOp.getOutChain().getType(),
              /*inputs=*/allReduceOp.getInputs(),
              /*signalBuffers=*/allReduceOp.getSignalBuffers(),
              /*residual=*/residualOperands,
              /*gamma1=*/gamma1Operands,
              /*gamma2=*/gamma2Operands,
              /*scale=*/scaleOperands,
              /*epsilon1=*/rewriter.getF32FloatAttr(epsilon1),
              /*epsilon2=*/rewriter.getF32FloatAttr(epsilon2),
              /*weight_offset=*/rewriter.getF32FloatAttr(weightOffset),
              /*multiply_before_cast=*/
              outerNormOps.begin()->second.getMultiplyBeforeCastAttr(),
              /*inChain=*/allReduceOp.getInChain());
      rewireAndErase(fusedOp.getOutChain(), fusedOp.getOutResidual(),
                     fusedOp.getOutput());
      return true;
    }

    auto fusedOp = MO::Composite::AllReduceRMSNormFusedResidualAddOp::create(
        rewriter, allReduceOp.getLoc(),
        /*output=*/outputTypes,
        /*outResidual=*/outResidualTypes,
        /*outChain=*/allReduceOp.getOutChain().getType(),
        /*inputs=*/allReduceOp.getInputs(),
        /*signalBuffers=*/allReduceOp.getSignalBuffers(),
        /*residual=*/residualOperands,
        /*gamma1=*/gamma1Operands,
        /*gamma2=*/gamma2Operands,
        /*epsilon1=*/rewriter.getF32FloatAttr(epsilon1),
        /*epsilon2=*/rewriter.getF32FloatAttr(epsilon2),
        /*weight_offset=*/rewriter.getF32FloatAttr(weightOffset),
        /*multiply_before_cast=*/
        outerNormOps.begin()->second.getMultiplyBeforeCastAttr(),
        /*inChain=*/allReduceOp.getInChain());
    rewireAndErase(fusedOp.getOutChain(), fusedOp.getOutResidual(),
                   fusedOp.getOutput());
    return true;
  }

private:
  bool resolvesOnEveryDevice(StringRef compositeName) {
    return llvm::all_of(allReduceOp.getOutputs(), [&](Value out) {
      return registry.resolvesKernel(
          compositeName, cast<TensorValue>(out).getType().getDeviceRef());
    });
  }

  // The value the outer norm reads: the multiply on the scaled boundary, the
  // add otherwise.
  Value getPreOuter(DeviceRefAttr device) {
    return scaled ? Value(mulOps.at(device).getResult())
                  : Value(addOps.at(device).getResult());
  }

  bool matchBoundary(TensorValue out) {
    DeviceRefAttr device = out.getType().getDeviceRef();
    auto innerNorm = getSoleUser<MO::Composite::ReduceRMSNormOp>(out);
    if (!innerNorm)
      return false;
    auto addOp = getSoleUser<MO::AddOp>(innerNorm.getResult());
    if (!addOp || addOp.getOperands().size() != 2)
      return false;
    Value residual = addOp.getOperand(0) == innerNorm.getResult()
                         ? addOp.getOperand(1)
                         : addOp.getOperand(0);
    // In `add(n, n)` the residual is an op this rewrite erases.
    if (residual == innerNorm.getResult())
      return false;

    // A sole `mul` of the add by a broadcast scalar makes this the scaled
    // boundary. Every device has to agree.
    MO::MulOp mulOp = getSoleUser<MO::MulOp>(addOp.getResult());
    Value scale;
    if (mulOp && mulOp.getOperands().size() == 2)
      scale = mulOp.getOperand(0) == addOp.getResult()
                  ? getBroadcastScalarSource(mulOp.getOperand(1))
                  : getBroadcastScalarSource(mulOp.getOperand(0));
    bool thisScaled = mulOp && static_cast<bool>(scale);
    if (!innerNormOps.empty() && thisScaled != scaled)
      return false;
    Value normInput = thisScaled ? Value(mulOp.getResult()) : addOp.getResult();

    // The intermediate can have other users, normalizations among them. The
    // op absorbs the earliest norm it can carry, and every other user reads
    // the intermediate from `outResidual`.
    MO::Composite::ReduceRMSNormOp outerNorm;
    for (Operation *user : normInput.getUsers()) {
      auto candidate = dyn_cast<MO::Composite::ReduceRMSNormOp>(user);
      if (!candidate || candidate.getInput() != normInput)
        continue;
      if (candidate.getMultiplyBeforeCast() !=
          innerNorm.getMultiplyBeforeCast())
        continue;
      // A weight's transfer can sit after the collective
      // without reading its result, so it moves above the collective.
      if (!makeAvailableBeforeAllReduce(candidate.getWeight()))
        continue;
      if (!outerNorm || candidate->isBeforeInBlock(outerNorm))
        outerNorm = candidate;
    }
    if (!outerNorm)
      return false;

    // The op has an epsilon per norm and one weight_offset for both, shared
    // by every device, so all of them have to be constants that agree.
    std::optional<float> e1 =
        toFloat(getConstantScalarFloat(innerNorm.getEpsilon()));
    std::optional<float> e2 =
        toFloat(getConstantScalarFloat(outerNorm.getEpsilon()));
    std::optional<float> w1 =
        toFloat(getConstantScalarFloat(innerNorm.getWeightOffset()));
    std::optional<float> w2 =
        toFloat(getConstantScalarFloat(outerNorm.getWeightOffset()));
    if (!e1 || !e2 || !w1 || !w2 || *w1 != *w2)
      return false;
    if (scalarsSeen &&
        (*e1 != epsilon1 || *e2 != epsilon2 || *w1 != weightOffset))
      return false;
    epsilon1 = *e1;
    epsilon2 = *e2;
    weightOffset = *w1;
    scalarsSeen = true;

    // The fused op goes where the collective is, so the operands it takes
    // from further down the chain have to be available there.
    if (!makeAvailableBeforeAllReduce(residual) ||
        !makeAvailableBeforeAllReduce(innerNorm.getWeight()))
      return false;
    if (thisScaled && !makeAvailableBeforeAllReduce(scale))
      return false;

    innerNormOps[device] = innerNorm;
    outerNormOps[device] = outerNorm;
    addOps[device] = addOp;
    residualValues[device] = residual;
    if (thisScaled) {
      mulOps[device] = mulOp;
      scaleValues[device] = scale;
    }
    scaled = thisScaled;
    return true;
  }

  // Makes `v` available before the collective, moving its producer and the
  // effect-free ops that producer reads above the collective when needed.
  // Fails when `v` reads the collective's result, or when a producer has
  // effects or sits in a block that neither holds nor encloses the collective.
  // Moving such a producer earlier doesn't change what it computes, so a later
  // failed match can leave it moved.
  bool makeAvailableBeforeAllReduce(Value v) {
    Operation *def = v.getDefiningOp();
    if (!def)
      return true;
    if (def->getBlock() != allReduceOp->getBlock())
      return isBeforeEnclosingOp(def);
    if (def->isBeforeInBlock(allReduceOp))
      return true;
    // A region can capture values the operand walk below doesn't see.
    if (def == allReduceOp || def->getNumRegions() != 0 ||
        !mlir::isMemoryEffectFree(def))
      return false;
    for (Value operand : def->getOperands())
      if (!makeAvailableBeforeAllReduce(operand))
        return false;
    rewriter.moveOpBefore(def, allReduceOp);
    moved = true;
    return true;
  }

  // Whether `def` sits in a block that encloses the collective, ahead of the op
  // there that holds it. Its value is then available at the collective.
  bool isBeforeEnclosingOp(Operation *def) const {
    Operation *enclosing = def->getBlock()->findAncestorOpInBlock(*allReduceOp);
    return enclosing && def->isBeforeInBlock(enclosing);
  }

  MO::AllReduceSumOp allReduceOp;
  const MOGG::MojoRegistry &registry;
  mlir::RewriterBase &rewriter;
  bool moved = false;
  llvm::DenseMap<DeviceRefAttr, MO::Composite::ReduceRMSNormOp> innerNormOps;
  llvm::DenseMap<DeviceRefAttr, MO::Composite::ReduceRMSNormOp> outerNormOps;
  llvm::DenseMap<DeviceRefAttr, MO::MulOp> mulOps;
  llvm::DenseMap<DeviceRefAttr, MO::AddOp> addOps;
  llvm::DenseMap<DeviceRefAttr, Value> residualValues;
  llvm::DenseMap<DeviceRefAttr, Value> scaleValues;
  float epsilon1 = 0.0f;
  float epsilon2 = 0.0f;
  float weightOffset = 0.0f;
  bool scalarsSeen = false;
  // Set by the first device's match. A later device that disagrees fails the
  // match.
  bool scaled = false;
};

struct FuseAllReduceAddRMSNormQuantFP8PatternMatcher {
public:
  FuseAllReduceAddRMSNormQuantFP8PatternMatcher(
      MO::AllReduceSumOp allReduceOp, DeviceRefAttr targetDevice,
      const MOGG::MojoRegistry &registry, mlir::RewriterBase &rewriter)
      : allReduceOp(allReduceOp), targetDevice(targetDevice),
        registry(registry), rewriter(rewriter) {}

  bool apply() {
    unsigned devicesCount = allReduceOp.getOutputs().size();
    // The fused composite op has no group concept; a grouped allreduce
    // (independent subgroups, e.g. TP groups under DP) must not fuse.
    int64_t groupSize = allReduceOp.getGroupSizeAttr().getInt();
    if (groupSize != 0 && groupSize != static_cast<int64_t>(devicesCount))
      return false;
    for (Value out : allReduceOp.getOutputs()) {
      if (!matchFusedAllReducePath(cast<TensorValue>(out)))
        return false;
    }
    if (residualOps.size() != devicesCount)
      return false;
    // A mix of quantizing and plain chains has no composite to lower to.
    quantizes = !quantizeOps.empty();
    if (quantizes && quantizeOps.size() != devicesCount)
      return false;
    // The composite carries one epsilon, weight_offset and cast order for
    // every device.
    MO::Composite::ReduceRMSNormOp firstNorm = rmsNormOps.begin()->second;
    for (auto &[device, rmsNormOp] : rmsNormOps)
      if (rmsNormOp.getEpsilonAttr() != firstNorm.getEpsilonAttr() ||
          rmsNormOp.getWeightOffsetAttr() != firstNorm.getWeightOffsetAttr() ||
          rmsNormOp.getMultiplyBeforeCast() !=
              firstNorm.getMultiplyBeforeCast())
        return false;
    // Whether the quantize folds in at all. The folded epilogue makes the
    // composite's output the quantized rows, so it replaces the norm's result:
    // a chain whose norm is read by anything other than the quantize keeps the
    // composite that stops at the norm, or that other reader would be left
    // without the rows it asked for.
    foldsQuantize = quantizes && normFeedsOnlyTheQuantize();

    rewriter.setInsertionPointAfter(allReduceOp);
    // The stand-in for `scale_ub` is the compiler's own value, not something
    // the graph wrote, so it keeps the allreduce's location rather than joining
    // the composite's fused one.
    Location fusedLoc = fusedSourceLoc();
    if (!foldsQuantize)
      unreadScaleUb =
          MO::ConstantOp::create(rewriter, allReduceOp.getLoc(), 1.0f)
              .getResult();

    llvm::SmallVector<Type> outputTypes;
    llvm::SmallVector<Type> outScaleTypes;
    llvm::SmallVector<Type> outResidualTypes;
    llvm::SmallVector<Value> residualOperands;
    llvm::SmallVector<Value> gammaOperands;
    llvm::SmallVector<Value> scaleUbOperands;
    for (Value out : allReduceOp.getOutputs()) {
      DeviceRefAttr device = cast<TensorValue>(out).getType().getDeviceRef();
      MO::Composite::ReduceRMSNormOp rmsNormOp = rmsNormOps.at(device);
      outputTypes.push_back(normedResultFor(device).getType());
      outScaleTypes.push_back(scaleTypeFor(device));
      scaleUbOperands.push_back(scaleUbFor(device));
      outResidualTypes.push_back(residualOps.at(device).getResult().getType());
      residualOperands.push_back(residualValues.at(device));
      gammaOperands.push_back(rmsNormOp.getWeight());
    }

    auto allReduceFusedOp =
        MO::Composite::AllReduceAddRMSNormQuantFP8Op::create(
            rewriter, fusedLoc,
            /*output=*/outputTypes,
            /*outScale=*/outScaleTypes,
            /*outResidual=*/outResidualTypes,
            /*outChain=*/allReduceOp.getOutChain().getType(),
            /*inputs=*/allReduceOp.getInputs(),
            /*signalBuffers=*/allReduceOp.getSignalBuffers(),
            /*residual=*/residualOperands,
            /*gamma=*/gammaOperands,
            /*scaleUb=*/scaleUbOperands,
            /*inChain=*/allReduceOp.getInChain(),
            /*epsilon=*/firstNorm.getEpsilonAttr(),
            /*weight_offset=*/firstNorm.getWeightOffsetAttr(),
            /*multiply_before_cast=*/firstNorm.getMultiplyBeforeCastAttr());

    rewriter.replaceAllUsesWith(allReduceOp.getOutChain(),
                                allReduceFusedOp.getOutChain());

    for (auto [i, out] : llvm::enumerate(allReduceOp.getOutputs())) {
      DeviceRefAttr device = cast<TensorValue>(out).getType().getDeviceRef();
      MO::AddOp residualOp = residualOps.at(device);
      MO::Composite::ReduceRMSNormOp rmsNormOp = rmsNormOps.at(device);
      // Replace the intermediate result.
      rewriter.replaceAllUsesExcept(residualOp.getResult(),
                                    allReduceFusedOp.getOutResidual()[i],
                                    rmsNormOp);

      rewriter.replaceAllUsesWith(normedResultFor(device),
                                  allReduceFusedOp.getOutput()[i]);
      // Unfolded, the quantize is that replacement's only user: it now reads
      // the fused norm and writes the scales itself.
      if (foldsQuantize)
        rewriter.replaceAllUsesWith(quantizeOps.at(device).getResult(1),
                                    allReduceFusedOp.getOutScale()[i]);
    }

    for (Value out : allReduceOp.getOutputs()) {
      DeviceRefAttr device = cast<TensorValue>(out).getType().getDeviceRef();
      if (foldsQuantize)
        rewriter.eraseOp(quantizeOps.at(device));
      rewriter.eraseOp(rmsNormOps.at(device));
      if (residualOps.at(device)->use_empty())
        rewriter.eraseOp(residualOps.at(device));
    }
    if (allReduceOp->use_empty())
      rewriter.eraseOp(allReduceOp);
    return true;
  }

private:
  MO::AllReduceSumOp allReduceOp;
  DeviceRefAttr targetDevice;
  const MOGG::MojoRegistry &registry;
  mlir::RewriterBase &rewriter;
  llvm::DenseMap<DeviceRefAttr, MO::AddOp> residualOps;
  llvm::DenseMap<DeviceRefAttr, MO::Composite::ReduceRMSNormOp> rmsNormOps;
  llvm::DenseMap<DeviceRefAttr, MO::Composite::QuantizeDynamicScaledFP8Op>
      quantizeOps;
  llvm::DenseMap<DeviceRefAttr, Value> residualValues;
  bool quantizes = false;
  // Whether the composite's own launch writes the quantized output, which it
  // cannot when the norm has a reader besides the quantize.
  bool foldsQuantize = false;
  // Stands in for `scale_ub`; the kernel's scale clamp never reads it.
  Value unreadScaleUb;

  /// The locations of every op the composite replaces, the allreduce first and
  /// then each device's chain in device order: a warning or a Python stack
  /// trace resolved through the composite has to name the ops that became it,
  /// and the allreduce alone does not describe the norm or the quantize
  /// (QA-C1).
  Location fusedSourceLoc() {
    llvm::SmallVector<Location> locations{allReduceOp.getLoc()};
    for (Value out : allReduceOp.getOutputs()) {
      DeviceRefAttr device = cast<TensorValue>(out).getType().getDeviceRef();
      locations.push_back(residualOps.at(device).getLoc());
      locations.push_back(rmsNormOps.at(device).getLoc());
      // The quantize's own op survives a tapped norm, so only a folded one is
      // part of the composite.
      if (foldsQuantize)
        locations.push_back(quantizeOps.at(device).getLoc());
    }
    return FusedLoc::get(rewriter.getContext(), locations);
  }

  /// Whether every device's norm is read by nothing but its quantize.
  bool normFeedsOnlyTheQuantize() {
    for (auto &[device, rmsNormOp] : rmsNormOps) {
      Value normed = rmsNormOp.getResult();
      if (!normed.hasOneUse())
        return false;
      if (*normed.getUsers().begin() != quantizeOps.at(device))
        return false;
    }
    return true;
  }

  Value normedResultFor(DeviceRefAttr device) {
    return foldsQuantize ? quantizeOps.at(device).getResult(0)
                         : rmsNormOps.at(device).getResult();
  }

  Type scaleTypeFor(DeviceRefAttr device) {
    return foldsQuantize ? quantizeOps.at(device).getResult(1).getType()
                         : makeUnwrittenScaleType(cast<TensorType>(
                               rmsNormOps.at(device).getResult().getType()));
  }

  Value scaleUbFor(DeviceRefAttr device) {
    return foldsQuantize ? quantizeOps.at(device).getOperand(1) : unreadScaleUb;
  }

  bool matchFusedAllReducePath(TensorValue allReduceOut) {
    DeviceRefAttr device = allReduceOut.getType().getDeviceRef();
    ASSERT_STREAM(device,
                  "all reduce outputs must be assigned to a specific device");
    // This device's ops were already matched.
    if (residualOps.contains(device))
      return false;

    MO::AddOp residualOp;
    MO::Composite::ReduceRMSNormOp rmsNormOp;
    MO::Composite::QuantizeDynamicScaledFP8Op quantizeOp;
    Value residualValue;

    // Match add + rms_norm + mo.composite.quantize_dynamic_scaled_fp8
    if (!matchResidualOp(allReduceOut, residualOp, residualValue))
      return false;

    if (!matchRMSNormOp(residualOp.getResult(), rmsNormOp))
      return false;

    // Optional; a null quantizeOp selects the kernel's no-quantize path.
    matchQuantizeOp(rmsNormOp.getResult(), quantizeOp);

    if (!verifyFusedAllReducePath(
            allReduceOut.getType(), residualOp, rmsNormOp, quantizeOp, registry,
            MO::Composite::AllReduceAddRMSNormQuantFP8Op::getOperationName()))
      return false;

    residualOps[device] = residualOp;
    rmsNormOps[device] = rmsNormOp;
    if (quantizeOp)
      quantizeOps[device] = quantizeOp;
    residualValues[device] = residualValue;
    return true;
  }
};

//===----------------------------------------------------------------------===//
// FuseParallelBundledAllReduceAddRMSNormQuantFP8PatternMatcher
//
// Cross-boundary parallel-region matcher. Given
//
//   mo.parallel(%arg) in (%inBundle : ...) buffers(...) chain(%c) -> ... {
//     ... = mo.bundled.expand(%arg) ...
//     %out, %ch_out = mo.bundled.allreduce.sum(...)
//     mo.yield %out
//   }
//   %r0..N = mo.tensor.unbundle(%bundle_result)
//   // Per-device chain, OUTSIDE the parallel:
//   %add_i  = mo.add(%residual_i, %r_i)
//   %norm_i = mo.composite.reduce.rms_norm(%add_i, %gamma_i, %eps, %wo)
//   %q_i:2  = mo.composite.quantize_dynamic_scaled_fp8(%norm_i, %scale_ub)
//
// rebuilds the parallel with two extra bundle inputs (residuals, gammas)
// and three bundle results (FP8 outputs, scales, post-add residuals),
// replacing the in-body `bundled.allreduce.sum` with the fused
// `bundled.allreduce_add_rms_norm_quant_fp8` op.
//
// Per-launch shared scalars (epsilon, weight_offset, scale_ub) are
// captured directly from the outer scope via the parallel's graph region.
//===----------------------------------------------------------------------===//

namespace {

/// Returns true if \p a and \p b have the same operation name, the same
/// number of operands and results, and identical attribute dictionaries
/// modulo the `device` attribute (which legitimately differs across
/// per-launch ops).
static bool opsMatchModuloDevice(Operation *a, Operation *b) {
  if (a->getName() != b->getName() ||
      a->getNumOperands() != b->getNumOperands() ||
      a->getNumResults() != b->getNumResults())
    return false;

  auto stripDevice = [](DictionaryAttr attrs) {
    SmallVector<NamedAttribute> filtered;
    filtered.reserve(attrs.size());
    for (NamedAttribute attr : attrs)
      if (attr.getName() != MO::kOperationDeviceRefAttrName)
        filtered.push_back(attr);
    return DictionaryAttr::get(attrs.getContext(), filtered);
  };
  return stripDevice(a->getAttrDictionary()) ==
         stripDevice(b->getAttrDictionary());
}

} // namespace

struct FuseParallelBundledAllReduceAddRMSNormQuantFP8PatternMatcher {
public:
  FuseParallelBundledAllReduceAddRMSNormQuantFP8PatternMatcher(
      MO::BundledAllReduceSumOp allReduceOp, const MOGG::MojoRegistry &registry,
      mlir::RewriterBase &rewriter)
      : allReduceOp(allReduceOp), registry(registry), rewriter(rewriter) {}

  bool apply() {
    if (!matchAll())
      return false;
    rewrite();
    return true;
  }

private:
  // Inputs.
  MO::BundledAllReduceSumOp allReduceOp;
  const MOGG::MojoRegistry &registry;
  mlir::RewriterBase &rewriter;

  // Captured during matching.
  MO::ParallelOp parallelOp;
  MO::YieldOp yieldOp;
  MO::TensorUnbundleOp unbundleOp;
  // Position of the seed's tensor result in the body's mo.yield, which
  // also indexes the parallel's corresponding bundle result.
  size_t yieldOperandIdx = 0;
  // Per-launch operand chains.
  SmallVector<MO::AddOp> addOps;
  SmallVector<MO::Composite::ReduceRMSNormOp> rmsNormOps;
  SmallVector<MO::Composite::QuantizeDynamicScaledFP8Op> quantizeOps;
  SmallVector<Value> residualValues;
  SmallVector<Value> gammaValues;
  // Captured (same SSA value across launches).
  Value scaleUbValue;

  bool matchAll() {
    // The fused op has no grouping or explicit rank, so avoid fusing.
    if (allReduceOp.getGroupSize() != 0 || allReduceOp.getPeerRank())
      return false;

    // 1. The seed must sit inside an mo.parallel body.
    parallelOp = allReduceOp->getParentOfType<MO::ParallelOp>();
    if (!parallelOp)
      return false;
    Block &body = parallelOp.getBodyRegion().front();
    yieldOp = cast<MO::YieldOp>(body.getTerminator());

    // 2. The seed's tensor result has exactly one use, and that use is
    //    the body's mo.yield.
    Value seedOut = allReduceOp.getOutput();
    if (!seedOut.hasOneUse())
      return false;
    OpOperand &use = *seedOut.getUses().begin();
    if (use.getOwner() != yieldOp.getOperation())
      return false;
    yieldOperandIdx = use.getOperandNumber();

    // 3. The corresponding parallel result (yield operand index ==
    //    parallel bundle result index) is consumed by exactly one
    //    mo.tensor.unbundle.
    size_t numBundles =
        parallelOp.getNumResults() - (parallelOp.hasChain() ? 1 : 0);
    if (yieldOperandIdx >= numBundles)
      return false;
    Value parallelResult = parallelOp.getResult(yieldOperandIdx);
    if (!parallelResult.hasOneUse())
      return false;
    unbundleOp = dyn_cast<MO::TensorUnbundleOp>(
        parallelResult.getUses().begin()->getOwner());
    if (!unbundleOp)
      return false;
    auto bundleTy = dyn_cast<MO::BundleType>(parallelResult.getType());
    if (!bundleTy)
      return false;
    size_t numLaunches = unbundleOp.getNumResults();
    if (numLaunches == 0 || bundleTy.getNumElements() != numLaunches)
      return false;

    // 4. Walk the per-launch add -> rms_norm -> quantize chain on each
    //    unbundled result. Track claimed ops so no op is the peer for more
    //    than one launch.
    addOps.assign(numLaunches, nullptr);
    rmsNormOps.assign(numLaunches, nullptr);
    quantizeOps.assign(numLaunches, nullptr);
    residualValues.assign(numLaunches, Value{});
    gammaValues.assign(numLaunches, Value{});
    llvm::SmallDenseSet<Operation *> claimedAdds, claimedNorms, claimedQuants;
    for (size_t i = 0; i < numLaunches; ++i) {
      Value launchAllredOut = unbundleOp.getResult(i);
      MO::AddOp addOp;
      Value residualValue;
      MO::Composite::ReduceRMSNormOp rmsNormOp;
      MO::Composite::QuantizeDynamicScaledFP8Op quantizeOp;
      if (!matchResidualOp(launchAllredOut, addOp, residualValue))
        return false;
      if (!matchRMSNormOp(addOp.getResult(), rmsNormOp))
        return false;
      if (!matchQuantizeOp(rmsNormOp.getResult(), quantizeOp))
        return false;
      // The rewrite erases the norm, and this composite has no form that stops
      // at it, so a norm read by anything besides its quantize stays unfused.
      if (!rmsNormOp.getResult().hasOneUse())
        return false;
      auto launchTy = dyn_cast<TensorType>(launchAllredOut.getType());
      if (!launchTy)
        return false;
      if (!verifyFusedAllReducePath(
              launchTy, addOp, rmsNormOp, quantizeOp, registry,
              MO::Composite::BundledAllReduceAddRMSNormQuantFP8Op::
                  getOperationName()))
        return false;
      if (!claimedAdds.insert(addOp.getOperation()).second ||
          !claimedNorms.insert(rmsNormOp.getOperation()).second ||
          !claimedQuants.insert(quantizeOp.getOperation()).second)
        return false;
      addOps[i] = addOp;
      rmsNormOps[i] = rmsNormOp;
      quantizeOps[i] = quantizeOp;
      residualValues[i] = residualValue;
      gammaValues[i] = rmsNormOp.getWeight();
    }

    // 5. Cross-launch structural match (modulo per-op `device` attr).
    for (size_t i = 1; i < numLaunches; ++i) {
      if (!opsMatchModuloDevice(addOps[0].getOperation(),
                                addOps[i].getOperation()))
        return false;
      if (!opsMatchModuloDevice(rmsNormOps[0].getOperation(),
                                rmsNormOps[i].getOperation()))
        return false;
      if (!opsMatchModuloDevice(quantizeOps[0].getOperation(),
                                quantizeOps[i].getOperation()))
        return false;
    }

    // 6. Captured operand: scale_ub must be the same SSA value on every
    //    launch. Step 5 already matched the rms_norm attributes.
    scaleUbValue = quantizeOps[0].getOperand(1);
    for (size_t i = 1; i < numLaunches; ++i) {
      if (quantizeOps[i].getOperand(1) != scaleUbValue)
        return false;
    }

    // 7. Per-launch bundle operands must be device-coherent with the
    //    corresponding launch device (taken from the bundle result's
    //    element type).
    for (size_t i = 0; i < numLaunches; ++i) {
      auto launchTy = cast<MO::TensorType>(bundleTy.getElementTypes()[i]);
      auto resTy = dyn_cast<MO::TensorType>(residualValues[i].getType());
      auto gammaTy = dyn_cast<MO::TensorType>(gammaValues[i].getType());
      if (!resTy || resTy.getDeviceRef() != launchTy.getDeviceRef())
        return false;
      if (!gammaTy || gammaTy.getDeviceRef() != launchTy.getDeviceRef())
        return false;
    }
    return true;
  }

  void rewrite() {
    auto *ctx = rewriter.getContext();
    Location loc = parallelOp.getLoc();
    size_t numLaunches = unbundleOp.getNumResults();

    // 1. Build residual and gamma bundles immediately before the parallel.
    rewriter.setInsertionPoint(parallelOp);
    SmallVector<Type> residualElemTypes, gammaElemTypes;
    residualElemTypes.reserve(numLaunches);
    gammaElemTypes.reserve(numLaunches);
    for (size_t i = 0; i < numLaunches; ++i) {
      residualElemTypes.push_back(residualValues[i].getType());
      gammaElemTypes.push_back(gammaValues[i].getType());
    }
    auto residualBundleTy = MO::BundleType::get(ctx, residualElemTypes);
    auto gammaBundleTy = MO::BundleType::get(ctx, gammaElemTypes);
    auto residualBundle = MO::TensorBundleOp::create(
        rewriter, loc, residualBundleTy, residualValues);
    auto gammaBundle =
        MO::TensorBundleOp::create(rewriter, loc, gammaBundleTy, gammaValues);

    // 2. Plan the new parallel's inputs and result types.
    SmallVector<Value> newInputs(parallelOp.getInputs().begin(),
                                 parallelOp.getInputs().end());
    newInputs.push_back(residualBundle.getResult());
    newInputs.push_back(gammaBundle.getResult());

    size_t numOldBundles =
        parallelOp.getNumResults() - (parallelOp.hasChain() ? 1 : 0);
    SmallVector<Type> newResultTypes;
    SmallVector<std::optional<size_t>> oldResultToNewIdx(
        parallelOp.getNumResults(), std::nullopt);
    for (size_t i = 0; i < numOldBundles; ++i) {
      if (i == yieldOperandIdx) {
        // Replace the seed's bundle with three new bundles
        // (output, scale, residual).
        oldResultToNewIdx[i] = newResultTypes.size();
        SmallVector<Type> outElemTypes, scaleElemTypes, residualOutElemTypes;
        for (size_t j = 0; j < numLaunches; ++j) {
          outElemTypes.push_back(quantizeOps[j].getResult(0).getType());
          scaleElemTypes.push_back(quantizeOps[j].getResult(1).getType());
          residualOutElemTypes.push_back(addOps[j].getResult().getType());
        }
        newResultTypes.push_back(MO::BundleType::get(ctx, outElemTypes));
        newResultTypes.push_back(MO::BundleType::get(ctx, scaleElemTypes));
        newResultTypes.push_back(
            MO::BundleType::get(ctx, residualOutElemTypes));
      } else {
        oldResultToNewIdx[i] = newResultTypes.size();
        newResultTypes.push_back(parallelOp.getResult(i).getType());
      }
    }
    if (parallelOp.hasChain()) {
      oldResultToNewIdx[parallelOp.getNumResults() - 1] = newResultTypes.size();
      newResultTypes.push_back(MO::ChainType::get(ctx));
    }

    auto newParallel = MO::ParallelOp::create(
        rewriter, loc, newInputs, parallelOp.getBuffers(),
        parallelOp.getInChain(), newResultTypes);

    // 3. Splice the body via IRMapping. Clone every op in the old body
    //    except the seed (which we replace with the fused op).
    Block &oldBody = parallelOp.getBodyRegion().front();
    Block &newBody = newParallel.getBodyRegion().front();
    IRMapping mapping;
    // The new body appends residual+gamma args before the trailing !mo.chain
    // arg, so the chain arg is mapped explicitly (old last -> new last).
    size_t numOrigInputs = parallelOp.getInputs().size();
    for (size_t i = 0; i < numOrigInputs; ++i)
      mapping.map(oldBody.getArgument(i), newBody.getArgument(i));
    Value residualArg = newBody.getArgument(numOrigInputs);
    Value gammaArg = newBody.getArgument(numOrigInputs + 1);
    if (parallelOp.hasChain())
      mapping.map(oldBody.getArguments().back(), newBody.getArguments().back());

    OpBuilder::InsertionGuard bodyGuard(rewriter);
    rewriter.setInsertionPointToEnd(&newBody);
    for (Operation &op : oldBody.without_terminator()) {
      if (&op == allReduceOp.getOperation())
        continue;
      rewriter.clone(op, mapping);
    }

    // Build the fused op in place of the seed. Peer inputs and the
    // chain operand come through the IRMapping; signal buffers and
    // scale_ub are captured from outer scope (the graph region
    // permits direct outer-SSA references).
    SmallVector<Value> fusedInputs;
    fusedInputs.reserve(allReduceOp.getInputs().size());
    for (Value peer : allReduceOp.getInputs())
      fusedInputs.push_back(mapping.lookupOrDefault(peer));
    SmallVector<Value> fusedSignals;
    fusedSignals.reserve(allReduceOp.getSignalBuffers().size());
    for (Value sig : allReduceOp.getSignalBuffers())
      fusedSignals.push_back(mapping.lookupOrDefault(sig));
    Value fusedChain = mapping.lookupOrDefault(allReduceOp.getInChain());

    auto fusedOp = MO::Composite::BundledAllReduceAddRMSNormQuantFP8Op::create(
        rewriter, allReduceOp.getLoc(),
        /*output=*/quantizeOps[0].getResult(0).getType(),
        /*outScale=*/quantizeOps[0].getResult(1).getType(),
        /*outResidual=*/addOps[0].getResult().getType(),
        /*outChain=*/MO::ChainType::get(ctx),
        /*inputs=*/fusedInputs,
        /*signalBuffers=*/fusedSignals,
        /*residual=*/residualArg,
        /*gamma=*/gammaArg,
        /*scaleUb=*/scaleUbValue,
        /*inChain=*/fusedChain,
        /*epsilon=*/rmsNormOps[0].getEpsilonAttr(),
        /*weight_offset=*/rmsNormOps[0].getWeightOffsetAttr(),
        /*multiply_before_cast=*/rmsNormOps[0].getMultiplyBeforeCastAttr(),
        // The parallel body has no rank of its own, so the kernel reads it
        // from the device id.
        /*peer_rank=*/nullptr);

    // The body yields the seed's out-chain (chained parallels); route it to the
    // fused op, which subsumes the seed.
    if (parallelOp.hasChain())
      mapping.map(allReduceOp.getOutChain(), fusedOp.getOutChain());

    // Build the new yield: keep all old yield operands, but in the slot
    // for the seed substitute the fused op's three tensor outputs.
    SmallVector<Value> newYieldOperands;
    for (auto [i, v] : llvm::enumerate(yieldOp.getOperands())) {
      if (i == yieldOperandIdx) {
        newYieldOperands.push_back(fusedOp.getOutput());
        newYieldOperands.push_back(fusedOp.getOutScale());
        newYieldOperands.push_back(fusedOp.getOutResidual());
      } else {
        newYieldOperands.push_back(mapping.lookupOrDefault(v));
      }
    }
    MO::YieldOp::create(rewriter, yieldOp.getLoc(), newYieldOperands);

    // 4. Unbundle each new bundle result and rewrite the per-device users.
    //    The post-add residual may have non-rms_norm consumers;
    //    replaceAllUsesExcept skips the rms_norm we're about to erase.
    rewriter.setInsertionPointAfter(newParallel);
    size_t newOutIdx = *oldResultToNewIdx[yieldOperandIdx];
    Value outBundle = newParallel.getResult(newOutIdx);
    Value scaleBundle = newParallel.getResult(newOutIdx + 1);
    Value residualBundleOut = newParallel.getResult(newOutIdx + 2);
    auto outUnbundle = MO::TensorUnbundleOp::create(
        rewriter, loc,
        cast<MO::BundleType>(outBundle.getType()).getElementTypes(), outBundle);
    auto scaleUnbundle = MO::TensorUnbundleOp::create(
        rewriter, loc,
        cast<MO::BundleType>(scaleBundle.getType()).getElementTypes(),
        scaleBundle);
    auto residualUnbundle = MO::TensorUnbundleOp::create(
        rewriter, loc,
        cast<MO::BundleType>(residualBundleOut.getType()).getElementTypes(),
        residualBundleOut);

    for (size_t i = 0; i < numLaunches; ++i) {
      rewriter.replaceAllUsesWith(quantizeOps[i].getResult(0),
                                  outUnbundle.getResult(i));
      rewriter.replaceAllUsesWith(quantizeOps[i].getResult(1),
                                  scaleUnbundle.getResult(i));
      rewriter.replaceAllUsesExcept(
          addOps[i].getResult(), residualUnbundle.getResult(i), rmsNormOps[i]);
    }

    // Route any non-seed bundle results and the chain to the new parallel.
    for (size_t i = 0; i < parallelOp.getNumResults(); ++i) {
      if (i == yieldOperandIdx)
        continue; // seed bundle is already routed via the new unbundles
      rewriter.replaceAllUsesWith(parallelOp.getResult(i),
                                  newParallel.getResult(*oldResultToNewIdx[i]));
    }

    // 5. Erase the now-dead per-device chain ops, the old unbundle, and
    //    the old parallel.
    for (size_t i = 0; i < numLaunches; ++i) {
      rewriter.eraseOp(quantizeOps[i]);
      rewriter.eraseOp(rmsNormOps[i]);
      rewriter.eraseOp(addOps[i]);
    }
    rewriter.eraseOp(unbundleOp);
    rewriter.eraseOp(parallelOp);
  }
};

//===----------------------------------------------------------------------===//
// LayerNorm + Ragged RoPE Fusion Pattern (mo.composite.layer_norm_rope_ragged)
//===----------------------------------------------------------------------===//
//
// Fuses:
//   normed      = layer_norm(input, gamma, beta, eps)
//   roped_in    = static.reshape(normed)  // unsqueeze, full tensor
//   roped_slice = slice(roped_in)[..., 0:rope_dim]  // prefix, last axis
//   passthrough = slice(normed)[..., rope_dim:]  // suffix, last axis
//   roped       = mo.composite.rope.ragged(roped_slice, row_offsets,
//                                          start_pos, freqs_cis)
//   result      = concat(static.reshape(roped), passthrough, axis=-1)
//
// into a single mo.composite.layer_norm_rope_ragged op.
//
// The unsqueeze applies to the whole normed tensor (as in the DeepSeekV3.2 /
// GLM-5.2 Indexer), so roped and passthrough are independent `mo.slice`s, not
// one `mo.split`. The rope width comes from rope.ragged's freqsCis operand, so
// the halves need not be even.
//===----------------------------------------------------------------------===//

/// True if `outTy` is `inTy` with one extra size-1 dimension inserted at
/// axis 1, i.e. an unsqueeze.
static bool insertsSingletonAtAxis1(MO::TensorType inTy, MO::TensorType outTy) {
  int64_t inRank = static_cast<int64_t>(inTy.getRank());
  if (static_cast<int64_t>(outTy.getRank()) != inRank + 1 || inRank < 1 ||
      outTy.getIntDim(1) != 1)
    return false;
  if (outTy.getIntDim(0) != inTy.getIntDim(0))
    return false;
  for (int64_t i = 1; i < inRank; ++i) {
    if (outTy.getIntDim(i + 1) != inTy.getIntDim(i))
      return false;
  }
  return true;
}

/// True if `slice`'s result differs from its input only along the last axis.
static bool sliceOnlyNarrowsLastAxis(MO::SliceOp slice) {
  auto inTy = cast<MO::TensorType>(slice.getInput().getType());
  auto outTy = cast<MO::TensorType>(slice.getResult().getType());
  if (inTy.getRank() != outTy.getRank())
    return false;
  for (int64_t i = 0, rank = inTy.getRank(); i < rank - 1; ++i) {
    if (inTy.getIntDim(i) != outTy.getIntDim(i))
      return false;
  }
  return true;
}

/// Reads the constant scalar at `index` in the rank-1 integer tensor `v`, if
/// `v` is produced by an MO::ConstantOp; otherwise returns nullopt.
static std::optional<int64_t> getConstantIndexElement(Value v, int64_t index) {
  auto constOp = v.getDefiningOp<MO::ConstantOp>();
  if (!constOp)
    return std::nullopt;
  ElementsAttr elements = constOp.getValue();
  if (index < 0 || index >= elements.getNumElements())
    return std::nullopt;
  // M::ArrayElementsAttr only supports element-wise iteration as `Attribute`
  // (see MAttrs.td's `NonContiguousIterableTypesT = tuple<Attribute>`), not
  // as `APInt`/`int64_t` directly.
  auto values = elements.getValues<Attribute>();
  auto intAttr = dyn_cast<IntegerAttr>(values[static_cast<size_t>(index)]);
  if (!intAttr)
    return std::nullopt;
  return intAttr.getValue().getSExtValue();
}

struct ReduceLayerNormRopeRaggedPattern
    : public MO::DeviceAwareRewritePattern<OpRewritePattern,
                                           MO::Composite::ReduceLayerNormOp> {
  ReduceLayerNormRopeRaggedPattern(MLIRContext *ctx)
      : DeviceAwareRewritePattern(ctx, 2) {}

  LogicalResult
  deviceAwareMatchAndRewrite(MO::Composite::ReduceLayerNormOp layerNormOp,
                             MO::DeviceAwareRewriter &rewriter) const override {
    Value normed = layerNormOp.getResult();
    auto normedTy = cast<MO::TensorType>(normed.getType());
    int64_t rank = static_cast<int64_t>(normedTy.getRank());
    int64_t lastAxis = rank - 1;

    // ---- 0. Step over a narrowing downcast between layer_norm and the ----
    // roped/passthrough slices (LayerNorm computed in f32, see
    // LayerNorm.__call__).
    Value ropeRoot = normed;
    MO::CastOp layerNormDowncast = nullptr;
    if (normed.hasOneUse()) {
      if (auto castOp = dyn_cast<MO::CastOp>(*normed.getUsers().begin())) {
        auto castTy = cast<MO::TensorType>(castOp.getResult().getType());
        auto from = normedTy.getDtype();
        auto to = castTy.getDtype();
        if (from.isFloat() && to.isFloat() &&
            to.getSizeInBytes() < from.getSizeInBytes()) {
          ropeRoot = castOp.getResult();
          layerNormDowncast = castOp;
        }
      }
    }

    // ---- 1. Find the roped branch: ropeRoot -> unsqueeze -> slice --------
    // (last-axis prefix) -> mo.composite.rope.ragged. The unsqueeze is a
    // `mo.static.reshape` inserting a singleton dim at axis 1.
    MO::Static::ReshapeOp unsqueezeOp = nullptr;
    MO::SliceOp ropedSliceOp = nullptr;
    MO::Composite::RopeRaggedOp ropeOp = nullptr;
    for (Operation *user : ropeRoot.getUsers()) {
      auto reshape = dyn_cast<MO::Static::ReshapeOp>(user);
      if (!reshape)
        continue;
      auto inTy = cast<MO::TensorType>(reshape.getInput().getType());
      auto outTy = cast<MO::TensorType>(reshape.getResult().getType());
      if (!insertsSingletonAtAxis1(inTy, outTy) ||
          !reshape.getResult().hasOneUse())
        continue;
      auto slice =
          dyn_cast<MO::SliceOp>(*reshape.getResult().getUsers().begin());
      if (!slice || !sliceOnlyNarrowsLastAxis(slice) ||
          !slice.getResult().hasOneUse())
        continue;
      auto rope = dyn_cast<MO::Composite::RopeRaggedOp>(
          *slice.getResult().getUsers().begin());
      if (!rope || rope.getInput() != slice.getResult())
        continue;
      unsqueezeOp = reshape;
      ropedSliceOp = slice;
      ropeOp = rope;
      break;
    }
    if (!ropeOp) {
      return rewriter.notifyMatchFailure(
          layerNormOp, "no unsqueeze+slice branch feeds a rope.ragged op");
    }
    // The backing kernel only implements interleaved RoPE; leave a
    // non-interleaved rope.ragged unfused.
    if (!ropeOp.getInterleaved()) {
      return rewriter.notifyMatchFailure(layerNormOp,
                                         "rope.ragged is not interleaved");
    }
    // The fused kernel derives the roped region from `freqs_cis`'s width
    // alone and always rotates the leading columns, so it cannot express a
    // rope that passes some of its own input through.
    if (ropeOp.getRopeFirst()) {
      return rewriter.notifyMatchFailure(layerNormOp,
                                         "rope.ragged already ropes a prefix");
    }

    // ---- 2. Find the passthrough branch: a direct last-axis slice on ----
    // ropeRoot itself (not through the unsqueeze).
    MO::SliceOp passthroughSliceOp = nullptr;
    for (Operation *user : ropeRoot.getUsers()) {
      if (user == unsqueezeOp.getOperation())
        continue;
      auto slice = dyn_cast<MO::SliceOp>(user);
      if (!slice || !sliceOnlyNarrowsLastAxis(slice))
        continue;
      passthroughSliceOp = slice;
      break;
    }
    if (!passthroughSliceOp) {
      return rewriter.notifyMatchFailure(
          layerNormOp,
          "no direct passthrough slice found on layer_norm output");
    }

    // ---- 3. Verify roped/passthrough are complementary, contiguous, ------
    // roped-first partitions of ropeRoot's last axis. mo.slice has no axis
    // attr, so check each slice's constant last-axis start.
    auto ropedTy = cast<MO::TensorType>(ropedSliceOp.getResult().getType());
    auto passthroughTy =
        cast<MO::TensorType>(passthroughSliceOp.getResult().getType());
    int64_t ropedWidth = ropedTy.getIntDim(ropedTy.getRank() - 1);
    int64_t passthroughWidth =
        passthroughTy.getIntDim(passthroughTy.getRank() - 1);
    if (ropedWidth == ShapedType::kDynamic ||
        passthroughWidth == ShapedType::kDynamic ||
        ropedWidth + passthroughWidth != normedTy.getIntDim(lastAxis)) {
      return rewriter.notifyMatchFailure(
          layerNormOp, "roped/passthrough widths are not complementary");
    }
    auto ropedStart =
        getConstantIndexElement(ropedSliceOp.getStart(), ropedTy.getRank() - 1);
    if (!ropedStart || *ropedStart != 0) {
      return rewriter.notifyMatchFailure(layerNormOp,
                                         "roped slice does not start at 0");
    }
    auto passthroughStart = getConstantIndexElement(
        passthroughSliceOp.getStart(), passthroughTy.getRank() - 1);
    if (!passthroughStart || *passthroughStart != ropedWidth) {
      return rewriter.notifyMatchFailure(
          layerNormOp,
          "passthrough slice does not start where the roped slice ends");
    }

    // ---- 4. rope.ragged's result feeds concat(reshape(roped), ------------
    // passthrough).
    Value ropeResult = ropeOp.getResult();
    if (!ropeResult.hasOneUse()) {
      return rewriter.notifyMatchFailure(
          layerNormOp, "rope.ragged result has multiple uses");
    }
    auto outputReshapeOp =
        dyn_cast<MO::Static::ReshapeOp>(*ropeResult.getUsers().begin());
    if (!outputReshapeOp) {
      return rewriter.notifyMatchFailure(
          layerNormOp, "rope.ragged result not consumed by a static.reshape");
    }
    Value concatRopedOperand = outputReshapeOp.getResult();
    if (!concatRopedOperand.hasOneUse()) {
      return rewriter.notifyMatchFailure(
          layerNormOp, "reshaped rope.ragged result has multiple uses");
    }
    auto concatOp =
        dyn_cast<MO::ConcatOp>(*concatRopedOperand.getUsers().begin());
    if (!concatOp) {
      return rewriter.notifyMatchFailure(
          layerNormOp, "reshaped rope.ragged result not consumed by concat");
    }
    if (normalizeAxis(concatOp.getAxisAttr().getInt(), rank) != lastAxis) {
      return rewriter.notifyMatchFailure(
          layerNormOp, "concat axis differs from layer_norm axis");
    }
    // The fused op emits roped columns first, so a reversed concat would
    // silently transpose the output.
    if (concatOp.getInputs().size() != 2 ||
        concatOp.getInputs()[0] != concatRopedOperand ||
        concatOp.getInputs()[1] != passthroughSliceOp.getResult()) {
      return rewriter.notifyMatchFailure(
          layerNormOp,
          "concat inputs are not in expected order (roped, passthrough)");
    }

    // ---- 5. Device consistency check --------------------------------------
    *rewriter.pushOp() = unsqueezeOp;
    *rewriter.pushOp() = ropedSliceOp;
    *rewriter.pushOp() = passthroughSliceOp;
    *rewriter.pushOp() = ropeOp;
    *rewriter.pushOp() = outputReshapeOp;
    *rewriter.pushOp() = concatOp;
    if (layerNormDowncast)
      *rewriter.pushOp() = layerNormDowncast;
    if (!rewriter.addOps()) {
      return rewriter.notifyMatchFailure(
          layerNormOp, "matched ops have inconsistent devices");
    }

    // ---- 6. Create fused op and replace uses ------------------------------
    auto outputTy = cast<MO::TensorType>(concatOp.getResult().getType());
    auto fusedOp = rewriter.create<MO::Composite::LayerNormRopeRaggedOp>(
        layerNormOp.getLoc(), outputTy, layerNormOp.getInput(),
        layerNormOp.getGamma(), layerNormOp.getBeta(), layerNormOp.getEpsilon(),
        ropeOp.getInputRowOffsets(), ropeOp.getStartPos(), ropeOp.getFreqsCis(),
        ropeOp.getInterleaved());

    rewriter.replaceAllUsesWith(concatOp.getResult(), fusedOp.getResult());

    // Erase ops from outermost (consumers) to innermost (producers).
    rewriter.eraseOp(concatOp);
    rewriter.eraseOp(outputReshapeOp);
    rewriter.eraseOp(ropeOp);
    rewriter.eraseOp(passthroughSliceOp);
    rewriter.eraseOp(ropedSliceOp);
    rewriter.eraseOp(unsqueezeOp);
    if (layerNormDowncast)
      rewriter.eraseOp(layerNormDowncast);
    rewriter.eraseOp(layerNormOp);

    return mlir::success();
  }
};

//===----------------------------------------------------------------------===//
// Split + Ragged RoPE + Concat Fusion Pattern
//===----------------------------------------------------------------------===//
//
// Fuses:
//   roped, passthrough = split(input, axis=-1)  // roped first
//   roped'             = mo.composite.rope.ragged(roped, row_offsets,
//                                                 start_pos, freqs_cis)
//   result             = concat(roped', passthrough, axis=-1)
//
// into a single full-width `mo.composite.rope.ragged` with `rope_first = true`,
// which rotates the leading `freqs_cis`-width columns of each head and passes
// the rest through, dropping the concat's copy and fusion barrier.
//
// The model uses two `ops.chunk` slices; PatternFusion runs
// SliceToSplitPattern first, so they have already become one `mo.split`.
//
// This is the DeepSeekV3.2/GLM-5.2 Indexer Q path. The K path is fused by
// ReduceLayerNormRopeRaggedPattern; the two cannot collide since that one
// requires the rope result's single use to be a `mo.static.reshape` and this
// one requires the concat.
//===----------------------------------------------------------------------===//

struct RopeRaggedSplitConcatPattern
    : public MO::DeviceAwareRewritePattern<OpRewritePattern,
                                           MO::Composite::RopeRaggedOp> {
  RopeRaggedSplitConcatPattern(MLIRContext *ctx)
      : DeviceAwareRewritePattern(ctx, 1) {}

  LogicalResult
  deviceAwareMatchAndRewrite(MO::Composite::RopeRaggedOp ropeOp,
                             MO::DeviceAwareRewriter &rewriter) const override {
    if (ropeOp.getRopeFirst()) {
      return rewriter.notifyMatchFailure(ropeOp,
                                         "rope.ragged already ropes a prefix");
    }
    // `rope_first` only has an interleaved (adjacent re/im) implementation:
    // the non-interleaved rotate-half pairing spans the whole head, so with
    // a leading roped region it would pair roped columns against
    // passthrough ones.
    if (!ropeOp.getInterleaved()) {
      return rewriter.notifyMatchFailure(ropeOp,
                                         "rope.ragged is not interleaved");
    }

    // ---- 1. The roped operand is the leading half of a 2-way split. ------
    auto splitOp = ropeOp.getInput().getDefiningOp<MO::SplitOp>();
    if (!splitOp) {
      return rewriter.notifyMatchFailure(ropeOp,
                                         "rope input is not a split result");
    }
    if (splitOp.getNumResults() != 2) {
      return rewriter.notifyMatchFailure(ropeOp, "split is not two-way");
    }
    // Split results are ordered by ascending start, so result 0 is the
    // leading region -- which is the only one `rope_first` can rotate.
    if (ropeOp.getInput() != splitOp.getResult(0)) {
      return rewriter.notifyMatchFailure(ropeOp,
                                         "rope does not consume the leading "
                                         "half of the split");
    }
    if (!splitOp.getResult(0).hasOneUse() ||
        !splitOp.getResult(1).hasOneUse()) {
      return rewriter.notifyMatchFailure(
          ropeOp, "split halves are used outside this subgraph");
    }

    Value source = splitOp.getInput();
    auto sourceTy = cast<MO::TensorType>(source.getType());
    int64_t rank = static_cast<int64_t>(sourceTy.getRank());
    int64_t lastAxis = rank - 1;
    if (normalizeAxis(splitOp.getAxisAttr().getInt(), rank) != lastAxis) {
      return rewriter.notifyMatchFailure(ropeOp,
                                         "split axis is not the last axis");
    }

    // ---- 2. The RoPE must cover the whole half it is given. --------------
    // `rope.ragged` already passes columns through when `freqs_cis` is
    // narrower than its input, and it does so at the *front* of the head.
    // Folding that into a `rope_first` op would relocate those columns to
    // the back, so only a half that is rotated end to end can be fused.
    auto ropedTy = cast<MO::TensorType>(splitOp.getResult(0).getType());
    int64_t ropedWidth = ropedTy.getIntDim(lastAxis);
    auto freqsTy = cast<MO::TensorType>(ropeOp.getFreqsCis().getType());
    int64_t freqsWidth = freqsTy.getIntDim(freqsTy.getRank() - 1);
    if (ropedWidth == ShapedType::kDynamic ||
        freqsWidth == ShapedType::kDynamic || freqsWidth != ropedWidth) {
      return rewriter.notifyMatchFailure(
          ropeOp, "rope does not span the whole roped half");
    }

    // ---- 3. The RoPE result feeds concat(roped, passthrough). ------------
    Value ropeResult = ropeOp.getResult();
    if (!ropeResult.hasOneUse()) {
      return rewriter.notifyMatchFailure(
          ropeOp, "rope.ragged result has multiple uses");
    }
    auto concatOp = dyn_cast<MO::ConcatOp>(*ropeResult.getUsers().begin());
    if (!concatOp) {
      return rewriter.notifyMatchFailure(
          ropeOp, "rope.ragged result is not consumed by a concat");
    }
    if (normalizeAxis(concatOp.getAxisAttr().getInt(), rank) != lastAxis) {
      return rewriter.notifyMatchFailure(ropeOp,
                                         "concat axis is not the roped axis");
    }
    // Operand order matters: the fused op emits roped columns first, so a
    // concat(passthrough, roped) would silently transpose the two halves.
    if (concatOp.getInputs().size() != 2 ||
        concatOp.getInputs()[0] != ropeResult ||
        concatOp.getInputs()[1] != splitOp.getResult(1)) {
      return rewriter.notifyMatchFailure(
          ropeOp,
          "concat inputs are not in expected order (roped, passthrough)");
    }

    // ---- 4. Device consistency check -------------------------------------
    *rewriter.pushOp() = splitOp;
    *rewriter.pushOp() = concatOp;
    if (!rewriter.addOps()) {
      return rewriter.notifyMatchFailure(
          ropeOp, "matched ops have inconsistent devices");
    }

    // ---- 5. Create the fused op and replace uses -------------------------
    auto outputTy = cast<MO::TensorType>(concatOp.getResult().getType());
    auto fusedOp = rewriter.create<MO::Composite::RopeRaggedOp>(
        ropeOp.getLoc(), outputTy, source, ropeOp.getInputRowOffsets(),
        ropeOp.getStartPos(), ropeOp.getFreqsCis(), ropeOp.getInterleaved(),
        /*rope_first=*/true, ropeOp.getOutputParamDecls());

    rewriter.replaceAllUsesWith(concatOp.getResult(), fusedOp.getResult());

    // Erase from consumers to producers.
    rewriter.eraseOp(concatOp);
    rewriter.eraseOp(ropeOp);
    rewriter.eraseOp(splitOp);

    return mlir::success();
  }
};

//===----------------------------------------------------------------------===//
// Matmul + Add Fusion Pattern (mo.matmul_add)
//===----------------------------------------------------------------------===//
//
// Fuses:
//   %mm  = mo.matmul(%a, %b) [transpose_b = ...]
//   %out = mo.add(%mm, %residual)   (or mo.add(%residual, %mm))
//
// Into:
//   %out = mo.matmul_add(%a, %b, %residual) {transpose_b = ...}
//
// The addend is either a rank-1 bias broadcast to the matmul's [M, N] output
// (`add(matmul, broadcast(bias_1d))`), which is fused unbroadcast, or a full
// rank-2 residual, which is fused as-is. A biased linear followed by a residual
// (`add(add(matmul, bias), residual)`) also matches: the composite op carries a
// single addend, so the bias is reassociated into the residual as one
// elementwise add. The fused op is GPU-only and requires a single consumer for
// the matmul result.
//
//===----------------------------------------------------------------------===//

static MO::MatmulOp matchMatmulOp(Value val, MO::Static::ReshapeOp &reshapeOp) {
  auto reshape = val.getDefiningOp<MO::Static::ReshapeOp>();
  if (!reshape)
    return val.getDefiningOp<MO::MatmulOp>();

  if (!reshape.getResult().hasOneUse())
    return nullptr;
  auto matmulOp = reshape.getInput().getDefiningOp<MO::MatmulOp>();
  if (!matmulOp)
    return nullptr;

  reshapeOp = reshape;
  return matmulOp;
}

// What a matched bias add contributes: the addend to fold into the residual,
// plus the ops the fold consumes, which the caller registers with `addOps`.
struct BiasFold {
  Value addend;
  Operation *add = nullptr;
  Operation *reshape = nullptr;
};

// Matches `add(matmul, inner)` feeding this add, so that
// `add(add(matmul, bias), residual)` -- a `Linear(bias=True)` followed by a
// residual -- can still fuse. The composite op carries one addend, so the
// caller folds the bias into the residual with a single elementwise add,
// which is far cheaper than leaving the matmul on the generic closure
// epilogue.
static MO::MatmulOp matchMatmulThroughAdd(Value val,
                                          MO::Static::ReshapeOp &reshapeOp,
                                          BiasFold &fold) {
  // Built locally and published only on a match, so a failed attempt on one
  // operand leaves nothing behind for the attempt on the other.
  BiasFold candidate;

  // The rank-2 bias add is reshaped back to the matmul's logical rank before
  // the residual add, so peel that reshape before looking for the add.
  MO::Static::ReshapeOp outerReshape;
  if (auto reshape = val.getDefiningOp<MO::Static::ReshapeOp>()) {
    if (!reshape.getResult().hasOneUse())
      return nullptr;
    outerReshape = reshape;
    candidate.reshape = reshape;
    val = reshape.getInput();
  }

  auto innerAdd = val.getDefiningOp<MO::AddOp>();
  if (!innerAdd || !innerAdd.getResult().hasOneUse())
    return nullptr;

  MO::Static::ReshapeOp innerReshape;
  MO::MatmulOp matmulOp;
  if ((matmulOp = matchMatmulOp(innerAdd.getInputX(), innerReshape))) {
    candidate.addend = innerAdd.getInputY();
  } else if ((matmulOp = matchMatmulOp(innerAdd.getInputY(), innerReshape))) {
    candidate.addend = innerAdd.getInputX();
  } else {
    return nullptr;
  }

  // One reshape is rewritten around the fused op; two would need a pair.
  if (outerReshape && innerReshape)
    return nullptr;

  reshapeOp = outerReshape ? outerReshape : innerReshape;
  candidate.add = innerAdd;
  fold = candidate;
  return matmulOp;
}
struct MatmulAddPattern
    : public MO::DeviceAwareRewritePattern<OpRewritePattern, MO::AddOp> {
  MatmulAddPattern(MLIRContext *ctx, const MOGG::MojoRegistry &registry)
      : DeviceAwareRewritePattern(ctx, 2), registry(registry) {}

private:
  const MOGG::MojoRegistry &registry;

  static bool wouldBlockPrologueFusion(Value value) {
    Operation *op = value.getDefiningOp();
    // Only block if the op has a single use: multi-use values cannot be
    // prologue-fused without recomputation, so there is no opportunity to
    // preserve by deferring matmul+add fusion.
    return op && value.hasOneUse() &&
           isa<MO::ElementWiseLike, MO::ViewLike>(op);
  }

  // Returns true if there are downstream elementwise ops that won't get
  // epilogue fused because fused_matmul_add does not support epilogue fusion.
  static bool wouldBlockEpilogueFusion(Value val) {
    while (true) {
      if (!val.hasOneUse())
        return false;
      Operation *user = *val.getUsers().begin();
      // Swim through reshapes.
      if (isa<MO::Static::ReshapeOp>(user)) {
        val = user->getResult(0);
        continue;
      }

      return isa<MO::ElementWiseLike>(user);
    }
  }

  static bool is1DTo2DBroadcast(MO::Static::BroadcastToOp broadcastOp) {
    TensorType inputTy = broadcastOp.getInput().getType();
    TensorType resultTy = broadcastOp.getResult().getType();
    if (inputTy.getRank() != 1 || resultTy.getRank() != 2)
      return false;

    auto inputInnerDim = inputTy.getDim(0);
    auto outputInnerDim = resultTy.getDim(1);
    return inputInnerDim == outputInnerDim;
  }

  static LogicalResult
  checkKernelConstraints(MO::MatmulOp matmulOp, MO::AddOp addOp,
                         MO::DeviceAwareRewriter &rewriter) {
    Type cType = matmulOp.getResult().getType().getElementType();
    Type aType = matmulOp.getInputA().getType().getElementType();
    Type bType = matmulOp.getInputB().getType().getElementType();
    if (!cType.isBF16() || !aType.isBF16() || !bType.isBF16())
      return rewriter.notifyMatchFailure(
          addOp, "fused_matmul_add requires bfloat16 input and output types");

    int64_t dimN = matmulOp.getResult().getType().getIntDim(1);
    int64_t dimK = matmulOp.getInputA().getType().getIntDim(1);
    if (dimN == mlir::ShapedType::kDynamic ||
        dimK == mlir::ShapedType::kDynamic)
      return rewriter.notifyMatchFailure(
          addOp, "fused_matmul_add does not support dynamic N or K dimensions");

    return success();
  }

  LogicalResult
  deviceAwareMatchAndRewrite(MO::AddOp addOp,
                             MO::DeviceAwareRewriter &rewriter) const override {
    auto resultTy = cast<MO::TensorType>(addOp.getResult().getType());
    DeviceRefAttr device = resultTy.getDeviceRef();
    if (!device)
      return rewriter.notifyMatchFailure(addOp, "no device");
    StringRef fusedName = MO::Composite::FusedMatmulAddOp::getOperationName();
    if (!registry.resolvesKernel(fusedName, device))
      return rewriter.notifyMatchFailure(addOp,
                                         noKernelMessage(fusedName, device));

    if (wouldBlockEpilogueFusion(addOp.getResult())) {
      return rewriter.notifyMatchFailure(
          addOp, "fused_matmul_add does not support epilogue fusion of "
                 "downstream elementwise ops");
    }

    // One input must be a matmul result; the other is the residual.
    Value lhs = addOp.getInputX();
    Value rhs = addOp.getInputY();
    MO::Static::ReshapeOp reshapeOp;
    MO::MatmulOp matmulOp;
    Value residual;

    // Set when an intervening bias add is folded into the residual below.
    BiasFold fold;

    if ((matmulOp = matchMatmulOp(lhs, reshapeOp))) {
      residual = rhs;
    } else if ((matmulOp = matchMatmulOp(rhs, reshapeOp))) {
      residual = lhs;
    } else if ((matmulOp = matchMatmulThroughAdd(lhs, reshapeOp, fold))) {
      residual = rhs;
    } else if ((matmulOp = matchMatmulThroughAdd(rhs, reshapeOp, fold))) {
      residual = lhs;
    } else {
      return rewriter.notifyMatchFailure(addOp,
                                         "neither input is a matmul result");
    }

    if (!matmulOp.getResult().hasOneUse()) {
      return rewriter.notifyMatchFailure(addOp,
                                         "matmul result has multiple uses");
    }

    if (failed(checkKernelConstraints(matmulOp, addOp, rewriter)))
      return failure();

    // A rank-1 bias is passed through unbroadcast so the kernel takes its 1D
    // epilogue path; a full rank-2 residual is passed as-is. A folded addend
    // keeps its broadcast, since it becomes an operand of a plain add.
    if (auto broadcastOp = residual.getDefiningOp<MO::Static::BroadcastToOp>();
        broadcastOp && !reshapeOp && !fold.addend &&
        is1DTo2DBroadcast(broadcastOp)) {
      residual = broadcastOp.getInput();
    }

    if (wouldBlockPrologueFusion(residual)) {
      return rewriter.notifyMatchFailure(
          addOp, "residual cannot be an elementwise op");
    }

    // The fold is emitted at the matmul's own result type, after the residual
    // has been reshaped to it: the bias broadcast is rank 2 while the residual
    // is the block's rank-3 activation.
    if (fold.addend &&
        fold.addend.getType() != matmulOp.getResult().getType()) {
      return rewriter.notifyMatchFailure(
          addOp, "bias type does not match the matmul result, cannot fold");
    }

    if (!rewriter.addOps({matmulOp, fold.add, fold.reshape})) {
      return rewriter.notifyMatchFailure(
          addOp, "matched ops have inconsistent devices");
    }

    if (reshapeOp) {
      residual = rewriter.create<MO::Static::ReshapeOp>(
          residual.getLoc(), matmulOp.getResult().getType(), residual);
    }

    // `(matmul + bias) + residual` is rewritten as `matmul + (bias + residual)`
    // so the single-addend composite op can take it. The reassociation rounds
    // differently in bf16, within the tolerance the epilogue already carries.
    if (fold.addend) {
      residual = rewriter.create<MO::AddOp>(addOp.getLoc(), residual.getType(),
                                            residual, fold.addend);
    }

    Value newOutput = rewriter.create<MO::Composite::FusedMatmulAddOp>(
        addOp.getLoc(), matmulOp.getResult().getType(), matmulOp.getInputA(),
        matmulOp.getInputB(), residual,
        rewriter.getBoolAttr(matmulOp.getTransposeB()));

    if (reshapeOp) {
      newOutput = rewriter.create<MO::Static::ReshapeOp>(
          reshapeOp.getLoc(), reshapeOp.getResult().getType(), newOutput);
    }

    rewriter.replaceOp(addOp, newOutput);
    return mlir::success();
  }
};

//===----------------------------------------------------------------------===//
// Matmul + SwiGLU Fusion Pattern
//===----------------------------------------------------------------------===//
//
// Fuses the gated-MLP epilogue a dense MLP stages:
//
//   %mm    = mo.matmul(%x, %w) [transpose_b = true]   ; %w: [2H, K]
//   %g, %u = mo.split(%mm, %sizes) [axis = 1]
//   %s     = mo.silu(%g)
//   %out   = mo.mul(%s, %u)                           ; [M, H]
//
// into `mo.composite.matmul_swiglu`, or `mo.composite.matmul_swiglu_bias`
// when a `[2H]` bias is added to the matmul result before the split. The
// kernel's epilogue pairs output columns (2i, 2i + 1) as (silu operand,
// multiplier), so the pattern permutes the weight's half-rows into adjacent
// rows; those ops depend only on the weight, so the constant pipeline folds
// them or lifts them to the init phase rather than running them per
// invocation.
//
// Only fires where a kernel is registered for the device. A block that keeps
// its activations at rank N (the [batch, tokens, hidden] layout) wraps the
// matmul in a reshape; the pattern peels it and re-applies it to the fused
// [M, H] result.
struct MatmulSwiGLUPattern
    : public MO::DeviceAwareRewritePattern<OpRewritePattern, MO::MulOp> {
  MatmulSwiGLUPattern(MLIRContext *ctx, const MOGG::MojoRegistry &registry)
      : DeviceAwareRewritePattern(ctx, 2), registry(registry) {}

private:
  const MOGG::MojoRegistry &registry;

  /// The fused kernel reads B as `[N, K]` rows, which `transpose_b` says
  /// directly or the `NK` layout the canonicalizer rederives implies. Packed
  /// weights carry their own packing.
  static bool hasReadableWeight(MO::MatmulOp matmul) {
    if (matmul.getPackedB())
      return false;
    auto layout = matmul.getInputB().getType().getLayoutAttr();
    return matmul.getTransposeB() || (layout && layout.getFormat() == "NK");
  }

  /// Permutes `value` so row `i` of its first half lands at row `2i` and row
  /// `i` of its second half at row `2i + 1`, by splitting its leading dimension
  /// into
  /// `[2, half]`, transposing those two, and flattening back. A rank-1 bias and
  /// a rank-2 weight go through the same three ops, and the result keeps
  /// `value`'s type.
  static TensorValue sigmaPermuteRows(Value value,
                                      DeviceAwareRewriter &rewriter) {
    auto type = cast<MO::TensorType>(value.getType());
    int64_t rank = type.getRank();
    int64_t rows = type.getIntDim(0);
    ASSERT_STREAM(rank >= 1, << "expected a bias or a weight");
    ASSERT_STREAM(rows % 2 == 0, << "gate/up rows must be even");

    // [2, half, <rest>] -> [half, 2, <rest>] -> [rows, <rest>].
    SmallVector<TypedAttr> halvesDims{rewriter.getDimAttr(2),
                                      rewriter.getDimAttr(rows / 2)};
    SmallVector<TypedAttr> pairsDims{rewriter.getDimAttr(rows / 2),
                                     rewriter.getDimAttr(2)};
    SmallVector<int64_t> perm{1, 0};
    for (int64_t dim = 1; dim < rank; ++dim) {
      halvesDims.push_back(type.getDim(dim));
      pairsDims.push_back(type.getDim(dim));
      perm.push_back(dim + 1);
    }

    Location loc = value.getLoc();
    TensorValue halves = rewriter.create<MO::Static::ReshapeOp>(
        loc, type.cloneWith(halvesDims).cloneWithoutLayout(), value);
    TensorValue pairs = rewriter.create<MO::TransposeOp>(
        loc, type.cloneWith(pairsDims).cloneWithoutLayout(), halves,
        rewriter.createHostConstant(loc, perm));
    return rewriter.create<MO::Static::ReshapeOp>(loc, type, pairs);
  }

  LogicalResult
  deviceAwareMatchAndRewrite(MO::MulOp mulOp,
                             MO::DeviceAwareRewriter &rewriter) const override {
    // `mul(silu(gate), up)`, with both operands halves of one split.
    MO::SiluOp siluOp = mulOp.getInputX().getDefiningOp<MO::SiluOp>();
    Value multiplier = mulOp.getInputY();
    if (!siluOp) {
      siluOp = mulOp.getInputY().getDefiningOp<MO::SiluOp>();
      multiplier = mulOp.getInputX();
    }
    if (!siluOp)
      return rewriter.notifyMatchFailure(mulOp, "neither input is mo.silu");

    auto splitOp = siluOp.getInput().getDefiningOp<MO::SplitOp>();
    if (!splitOp || splitOp->getNumResults() != 2 ||
        splitOp->getResult(0) != siluOp.getInput() ||
        splitOp->getResult(1) != multiplier)
      return rewriter.notifyMatchFailure(
          mulOp, "operands are not the halves of one mo.split");

    // The fused op absorbs the [M, 2H] intermediate and both elementwise
    // consumers, so nothing else may read them.
    if (!siluOp.getInput().hasOneUse() || !siluOp.getResult().hasOneUse() ||
        !multiplier.hasOneUse())
      return rewriter.notifyMatchFailure(mulOp,
                                         "split halves have other consumers");

    auto resultType = cast<MO::TensorType>(mulOp.getResult().getType());
    DeviceRefAttr device = resultType.getDeviceRef();
    if (!device)
      return rewriter.notifyMatchFailure(mulOp, "no device");
    if (!resultType.getElementType().isBF16())
      return rewriter.notifyMatchFailure(mulOp, "swiglu requires bfloat16");

    auto halvesType = dyn_cast<MO::TensorType>(multiplier.getType());
    if (!halvesType || halvesType != resultType || halvesType.getRank() < 2)
      return rewriter.notifyMatchFailure(mulOp,
                                         "unsupported split halves shape");
    int64_t rank = halvesType.getRank();
    if (normalizeAxis(splitOp.getAxisAttr().getInt(), rank) != rank - 1)
      return rewriter.notifyMatchFailure(mulOp,
                                         "split must be on the last axis");
    // Only the fused dimension has to be static; the leading ones are the
    // block's (batch, tokens), which stay dynamic.
    int64_t halfDim = halvesType.getIntDim(rank - 1);
    if (halfDim == mlir::ShapedType::kDynamic)
      return rewriter.notifyMatchFailure(mulOp,
                                         "split halves' width must be static");

    // A block keeps its activations at rank N, so the matmul's [M, 2H] result
    // is reshaped up to them. Peel that reshape and re-apply it to the fused
    // result: the fused op works on the rank-2 form.
    Value splitInput = splitOp.getInput();
    MO::Static::ReshapeOp activationReshape;
    if (auto reshape = splitInput.getDefiningOp<MO::Static::ReshapeOp>();
        reshape && reshape.getResult().hasOneUse()) {
      auto inputType = cast<MO::TensorType>(reshape.getInput().getType());
      auto outputType = cast<MO::TensorType>(reshape.getResult().getType());
      if (inputType.getRank() != 2 || inputType.getIntDim(1) != 2 * halfDim ||
          outputType.getIntDim(rank - 1) != 2 * halfDim)
        return rewriter.notifyMatchFailure(
            mulOp, "reshape must preserve the fused dimension");
      activationReshape = reshape;
      splitInput = reshape.getInput();
    }

    MO::Static::ReshapeOp biasReshape;
    BiasFold biasFold;
    MO::MatmulOp matmulOp =
        matchMatmulThroughAdd(splitInput, biasReshape, biasFold);
    if (biasReshape)
      return rewriter.notifyMatchFailure(
          mulOp, "matmul feeding the bias must not be reshaped");
    if (!matmulOp)
      matmulOp = splitInput.getDefiningOp<MO::MatmulOp>();
    Value bias = biasFold.addend;
    if (bias)
      if (auto broadcast = bias.getDefiningOp<MO::Static::BroadcastToOp>())
        bias = broadcast.getInput();
    if (!matmulOp || !matmulOp.getResult().hasOneUse())
      return rewriter.notifyMatchFailure(
          mulOp, "split input is not a single-use matmul result");
    if (!hasReadableWeight(matmulOp))
      return rewriter.notifyMatchFailure(
          mulOp, "matmul B operand is packed or not NK");

    auto aType = dyn_cast<MO::TensorType>(matmulOp.getInputA().getType());
    auto bType = dyn_cast<MO::TensorType>(matmulOp.getInputB().getType());
    if (!aType || !bType || aType.getRank() != 2 || bType.getRank() != 2)
      return rewriter.notifyMatchFailure(mulOp, "matmul inputs must be rank 2");
    if (!aType.getElementType().isBF16() || !bType.getElementType().isBF16())
      return rewriter.notifyMatchFailure(mulOp, "matmul inputs must be bf16");
    if (bType.getIntDim(0) == mlir::ShapedType::kDynamic ||
        bType.getIntDim(1) == mlir::ShapedType::kDynamic ||
        bType.getIntDim(0) != 2 * halfDim)
      return rewriter.notifyMatchFailure(
          mulOp, "weight's N must be twice the split halves' width");
    // TMA descriptors require 16-byte-aligned BF16 row strides.
    int64_t k = bType.getIntDim(1);
    if (halfDim <= 0 || k <= 0 || halfDim % 8 != 0 || k % 8 != 0)
      return rewriter.notifyMatchFailure(
          mulOp, "fused swiglu requires positive K and H multiples of 8");
    if (!dependsOnNoAliasConstantLikesOnly(
            matmulOp.getInputB().getDefiningOp()))
      return rewriter.notifyMatchFailure(mulOp,
                                         "weight is not built from constants");

    if (biasFold.add) {
      auto biasType = dyn_cast<MO::TensorType>(bias.getType());
      if (!biasType || biasType.getRank() != 1 ||
          biasType.getIntDim(0) != bType.getIntDim(0) ||
          !dependsOnNoAliasConstantLikesOnly(bias.getDefiningOp()))
        return rewriter.notifyMatchFailure(
            mulOp, "bias must be a rank-1 [2H] constant");
    }

    StringRef fusedName =
        biasFold.add ? MO::Composite::MatmulSwiGLUBiasOp::getOperationName()
                     : MO::Composite::MatmulSwiGLUOp::getOperationName();
    if (!registry.resolvesKernel(fusedName, device))
      return rewriter.notifyMatchFailure(mulOp,
                                         noKernelMessage(fusedName, device));

    if (!rewriter.addOps({matmulOp, splitOp, biasFold.add}))
      return rewriter.notifyMatchFailure(
          mulOp, "matched ops have inconsistent devices");

    // The fused op writes [M, H], where H is the halves' fused dimension.
    auto matmulType = cast<MO::TensorType>(matmulOp.getResult().getType());
    auto fusedType = matmulType.cloneWith(SmallVector<TypedAttr>{
        matmulType.getDim(0), rewriter.getDimAttr(halfDim)});
    auto weight = sigmaPermuteRows(matmulOp.getInputB(), rewriter);
    Value fused;
    if (biasFold.add) {
      fused = rewriter.create<MO::Composite::MatmulSwiGLUBiasOp>(
          mulOp.getLoc(), fusedType, matmulOp.getInputA(), weight,
          sigmaPermuteRows(bias, rewriter));
    } else {
      fused = rewriter.create<MO::Composite::MatmulSwiGLUOp>(
          mulOp.getLoc(), fusedType, matmulOp.getInputA(), weight);
    }
    if (activationReshape)
      fused = rewriter.create<MO::Static::ReshapeOp>(mulOp.getLoc(), resultType,
                                                     fused);

    // Replace the root before erasing its producers in dependency order.
    rewriter.replaceOp(mulOp, fused);
    for (Operation *dead : {siluOp.getOperation(), splitOp.getOperation(),
                            activationReshape.getOperation(), biasFold.add,
                            matmulOp.getOperation()})
      if (dead)
        rewriter.eraseOp(dead);
    return mlir::success();
  }
};

//===----------------------------------------------------------------------===//
// MegaFFN NVFP4 Fusion Pattern
//===----------------------------------------------------------------------===//
//
// Collapses the two-op NVFP4 MoE FFN chain
//
//   %down_in, %silu_scales =
//       mo.composite.grouped_matmul_swiglu_nvfp4(...)        // L1: gate-up
//   %out = mo.composite.grouped_matmul_block_scaled(
//       %down_in, %down_w, %silu_scales, ...)                // L2: down
//       (anchor)
//
// into a single `mo.composite.mega_ffn_nvfp4`, anchored on L2. The
// intermediate (`down_in`, `silu_scales`) is consumed only by L2 and dropped.
//
// Fires only where a kernel is registered for the device, and behind the
// `mega-ffn-enable` pass option. The kernel's host invariants (front-packed
// active experts, ids[e] >= 0 => tokens > 0, device-only routing buffers) are
// upstream EP-gate guarantees the pattern cannot prove statically; it only
// fires on the gate-up composite producer, which satisfies them.
struct MegaFFNNvfp4Pattern
    : public MO::DeviceAwareRewritePattern<
          OpRewritePattern, MO::Composite::GroupedMatmulBlockScaledOp> {
  // The fused path's tested envelope, not the scheduler's limit: the scheduler
  // addresses up to `MAX_EXPERTS` (256, mega_ffn_scheduler.mojo), but the NVFP4
  // MegaFFN kernels and the EP frontend are exercised only up to 128 experts.
  static constexpr int64_t kMaxNumExperts = 128;

  MegaFFNNvfp4Pattern(MLIRContext *ctx, const MOGG::MojoRegistry &registry)
      : DeviceAwareRewritePattern(ctx, 2), registry(registry) {}

private:
  const MOGG::MojoRegistry &registry;

public:
  LogicalResult
  deviceAwareMatchAndRewrite(MO::Composite::GroupedMatmulBlockScaledOp downOp,
                             MO::DeviceAwareRewriter &rewriter) const override {
    auto resultTy = cast<MO::TensorType>(downOp.getOutput().getType());
    DeviceRefAttr device = resultTy.getDeviceRef();
    if (!device)
      return rewriter.notifyMatchFailure(downOp, "no device");
    StringRef fusedName = MO::Composite::MegaFFNNvfp4Op::getOperationName();
    if (!registry.resolvesKernel(fusedName, device))
      return rewriter.notifyMatchFailure(downOp,
                                         noKernelMessage(fusedName, device));

    // The down op's activations must come from a gate-up SwiGLU+quant op (L1).
    auto l1 = downOp.getHiddenStates()
                  .getDefiningOp<MO::Composite::GroupedMatmulSwigluNvfp4Op>();
    if (!l1)
      return rewriter.notifyMatchFailure(
          downOp, "down activations not from grouped_matmul_swiglu_nvfp4");

    // The two outputs of L1 must be paired into L2: down_in == L1#0 (packed
    // activations) and the down a_scales == L1#1 (SwiGLU scale tile). Guards
    // against an unrelated block-scaled GMM that reads only one L1 output.
    if (downOp.getHiddenStates() != l1.getCPacked())
      return rewriter.notifyMatchFailure(
          downOp, "down activations are not L1's packed output");
    if (downOp.getAScales() != l1.getCSwigluScales())
      return rewriter.notifyMatchFailure(
          downOp, "down a_scales are not L1's SwiGLU scale output");

    // Both L1 outputs must feed only this down op; otherwise fusing would have
    // to re-materialize the intermediate.
    if (!l1.getCPacked().hasOneUse() || !l1.getCSwigluScales().hasOneUse())
      return rewriter.notifyMatchFailure(
          downOp, "L1 intermediate has more than one use");

    // Both legs must be driven by the same EP routing tensors so the fused
    // kernel's single scheduler can enumerate both legs' tiles. (num_active_
    // experts and expert_scales are per-leg and legitimately differ.)
    if (downOp.getExpertStartIndices() != l1.getExpertStartIndices() ||
        downOp.getExpertIds() != l1.getExpertIds() ||
        downOp.getAScaleOffsets() != l1.getAScaleOffsets() ||
        downOp.getEstimatedTotalM() != l1.getEstimatedTotalM())
      return rewriter.notifyMatchFailure(
          downOp, "L1 and L2 are driven by different routing tensors");

    // The fused kernel applies per-row input scales on the gate-up leg only.
    if (downOp.getHasARowScales())
      return rewriter.notifyMatchFailure(
          downOp, "mega_ffn does not take down-leg row scales");

    // num_experts is the leading dim of the rank-3 down weight; bail if it is
    // statically known to exceed the scheduler's hard limit.
    int64_t numExperts =
        cast<MO::TensorType>(downOp.getWeight().getType()).getIntDim(0);
    if (numExperts != mlir::ShapedType::kDynamic && numExperts > kMaxNumExperts)
      return rewriter.notifyMatchFailure(downOp, "num_experts exceeds 128");

    // Output must be bf16 (the fused kernel writes bf16 hidden states).
    if (!resultTy.getElementType().isBF16())
      return rewriter.notifyMatchFailure(downOp,
                                         "mega_ffn output must be bfloat16");

    if (!rewriter.addOps({l1, downOp}))
      return rewriter.notifyMatchFailure(
          downOp, "matched ops have inconsistent devices");

    Location loc = downOp.getLoc();
    MLIRContext *ctx = downOp.getContext();

    // ---- Mint the persistent `arrival_count` pool-slot buffer. ----
    //
    // The kernel hands off between legs via cross-CTA arrival counters
    // (strided by ATOMIC_PAD=32). Under `POST_SELF_CLEAN_UP` each launch
    // clears the half of each slot its predecessor used, so the buffer needs
    // one zeroing and must never be re-zeroed per launch. A persistent
    // `mo.buffer.create` with zero `initValue` is zeroed once at model load,
    // avoiding an in-graph fill that would race under ExecInvariantCodeMotion
    // or break under stream capture.
    //
    // Sized to bound `total_m_blocks` (sum over experts of
    // `ceildiv(tokens_e, MMA_N)`): with the smallest tile MMA_N=8 and at most
    // `numExperts` partial blocks, `ceildiv(M, 8) + numExperts + 1` suffices.
    // Over-allocation is safe. This needs an upper bound on M and a static
    // numExperts. The EP path has a statically-shaped activation buffer; a
    // dynamic row count (the TP path, whose rows are tokens * top_k) takes its
    // bound from L1's `max_total_m`, and the kernel op checks the actual row
    // count against the buffer before it launches.
    int64_t m =
        cast<MO::TensorType>(l1.getHiddenStates().getType()).getIntDim(0);
    if (m == mlir::ShapedType::kDynamic && l1.getMaxTotalM() > 0)
      m = l1.getMaxTotalM();
    if (m == mlir::ShapedType::kDynamic ||
        numExperts == mlir::ShapedType::kDynamic)
      return rewriter.notifyMatchFailure(
          downOp, "mega_ffn needs a static token count (or max_total_m) and "
                  "num_experts to size the arrival_count buffer");

    constexpr int64_t kAtomicPad = 32;
    constexpr int64_t kMinTokenBlock = 8;
    int64_t arrivalCountSize =
        ((m + kMinTokenBlock - 1) / kMinTokenBlock + numExperts + 1) *
        kAtomicPad;

    // uint32 element dtype, taken from a routing tensor (all ui32).
    DType u32 = cast<MO::TensorType>(downOp.getExpertStartIndices().getType())
                    .getDtype();
    auto arrivalTy = MO::BufferType::get(
        MO::TensorType::get(ctx, {arrivalCountSize}, u32, device));
    Value arrivalBuf = rewriter.create<MO::BufferCreateOp>(
        loc, arrivalTy,
        /*initValue=*/
        mlir::IntegerAttr::get(mlir::IntegerType::get(ctx, 32), 0));
    // Fresh chain: the buffer is minted here and touched only by the fused op,
    // so there is no prior mutation to sequence against.
    Value inChain = rewriter.create<MO::ChainCreateOp>(loc, ValueRange{});

    auto megaFFN = rewriter.create<MO::Composite::MegaFFNNvfp4Op>(
        loc, /*output=*/resultTy, /*outChain=*/MO::ChainType::get(ctx),
        /*hidden_states=*/l1.getHiddenStates(),
        /*gate_up_weight=*/l1.getWeight(),
        /*gate_up_a_scales=*/l1.getAScales(),
        /*gate_up_b_scales=*/l1.getBScales(),
        /*down_weight=*/downOp.getWeight(),
        /*down_b_scales=*/downOp.getBScales(),
        /*expert_start_indices=*/downOp.getExpertStartIndices(),
        /*expert_ids=*/downOp.getExpertIds(),
        /*a_scale_offsets=*/downOp.getAScaleOffsets(),
        /*gate_up_expert_scales=*/l1.getExpertScales(),
        /*gate_up_a_row_scales=*/l1.getARowScales(),
        /*down_expert_scales=*/downOp.getExpertScales(),
        /*c_input_scales=*/l1.getCInputScales(),
        /*estimated_total_m=*/downOp.getEstimatedTotalM(),
        /*gate_up_num_active_experts=*/l1.getNumActiveExperts(),
        /*down_num_active_experts=*/downOp.getNumActiveExperts(),
        /*arrival_count=*/arrivalBuf,
        /*inChain=*/inChain,
        /*has_gate_up_a_row_scales=*/l1.getHasARowScales(),
        /*prefill_dynamic_claim=*/l1.getPrefillDynamicClaim());

    // Forward L1's gated activation; the fused kernel builds it from these at
    // compile time, so dropping one would silently change the numerics.
    megaFFN->setAttr(l1.getActivationAttrName(),
                     mlir::StringAttr::get(ctx, l1.getActivation()));
    megaFFN->setAttr(l1.getSwigluAlphaAttrName(), l1.getSwigluAlpha());
    megaFFN->setAttr(l1.getSwigluLimitAttrName(), l1.getSwigluLimit());

    // downOp has a single result; the fused op's outChain is unused (the buffer
    // is touched only here).
    rewriter.replaceOp(downOp, megaFFN.getOutput());
    // L1 is now dead (single-use intermediate, checked above).
    rewriter.eraseOp(l1);
    return mlir::success();
  }
};

//===----------------------------------------------------------------------===//
// Moka MegaFFN NVFP4 Fusion Pattern
//===----------------------------------------------------------------------===//
//
// Matches the chain MegaFFNNvfp4Pattern matches, with a copy of its checks
// kept in step with it, and rewrites it to `moka.mega_ffn_nvfp4` with the
// recipe `selectMegaFFNRecipe` names. Behind MODULAR_MOKA_FUSE_MEGAFFN=1, and
// only where a kernel for `moka.mega_ffn_nvfp4` resolves on the device.
static std::optional<StringRef>
selectMegaFFNRecipe(DType tokens, DType weights, DType scales,
                    int64_t numExperts, int64_t n1, int64_t k1Bytes, int64_t n2,
                    int64_t k2Bytes, bool rowScales) {
  if (rowScales)
    return std::nullopt;
  if (tokens != DType::ui8 || weights != DType::ui8 ||
      scales != DType::f8e4m3fn)
    return std::nullopt;
  if (numExperts < 1 || numExperts > MegaFFNNvfp4Pattern::kMaxNumExperts)
    return std::nullopt;
  if (n1 % 128 != 0 || n2 % 128 != 0 || k1Bytes % 256 != 0 ||
      k2Bytes % 256 != 0)
    return std::nullopt;
  return StringRef("megaffn_nvfp4_decode");
}

static void replaceWithMokaRecipe(MO::DeviceAwareRewriter &rewriter,
                                  Operation *op, StringRef kernel,
                                  StringRef recipe, TypeRange resultTypes,
                                  ValueRange operands, DeviceRefAttr device,
                                  ArrayRef<NamedAttribute> parameters) {
  MLIRContext *ctx = op->getContext();
  SmallVector<NamedAttribute> params = {NamedAttribute(
      StringAttr::get(ctx, "recipe"), StringAttr::get(ctx, recipe))};
  params.append(parameters.begin(), parameters.end());
  auto custom = rewriter.create<MO::CustomOp>(
      op->getLoc(), resultTypes, operands, StringAttr::get(ctx, kernel), device,
      DictionaryAttr::get(ctx, params));
  rewriter.replaceOp(op, custom->getResults().take_front(op->getNumResults()));
}

struct MokaMegaFFNPattern
    : public MO::DeviceAwareRewritePattern<
          OpRewritePattern, MO::Composite::GroupedMatmulBlockScaledOp> {
  static constexpr StringLiteral kSymbol = "moka.mega_ffn_nvfp4";

  MokaMegaFFNPattern(MLIRContext *ctx, const MOGG::MojoRegistry &registry)
      : DeviceAwareRewritePattern(ctx, 3), registry(registry) {}

  static bool enabled() {
    const char *v = std::getenv("MODULAR_MOKA_FUSE_MEGAFFN");
    return v && StringRef(v) == "1";
  }

private:
  const MOGG::MojoRegistry &registry;

public:
  LogicalResult
  deviceAwareMatchAndRewrite(MO::Composite::GroupedMatmulBlockScaledOp downOp,
                             MO::DeviceAwareRewriter &rewriter) const override {
    if (!enabled())
      return rewriter.notifyMatchFailure(downOp, "moka megaffn not enabled");
    auto resultTy = cast<MO::TensorType>(downOp.getOutput().getType());
    DeviceRefAttr device = resultTy.getDeviceRef();
    if (!device)
      return rewriter.notifyMatchFailure(downOp, "no device");
    if (!registry.resolvesKernel(kSymbol, device))
      return rewriter.notifyMatchFailure(downOp,
                                         noKernelMessage(kSymbol, device));

    auto l1 = downOp.getHiddenStates()
                  .getDefiningOp<MO::Composite::GroupedMatmulSwigluNvfp4Op>();
    if (!l1)
      return rewriter.notifyMatchFailure(
          downOp, "down activations not from grouped_matmul_swiglu_nvfp4");
    if (downOp.getHiddenStates() != l1.getCPacked())
      return rewriter.notifyMatchFailure(
          downOp, "down activations are not L1's packed output");
    if (downOp.getAScales() != l1.getCSwigluScales())
      return rewriter.notifyMatchFailure(
          downOp, "down a_scales are not L1's SwiGLU scale output");
    if (!l1.getCPacked().hasOneUse() || !l1.getCSwigluScales().hasOneUse())
      return rewriter.notifyMatchFailure(
          downOp, "L1 intermediate has more than one use");
    if (downOp.getExpertStartIndices() != l1.getExpertStartIndices() ||
        downOp.getExpertIds() != l1.getExpertIds() ||
        downOp.getAScaleOffsets() != l1.getAScaleOffsets() ||
        downOp.getEstimatedTotalM() != l1.getEstimatedTotalM())
      return rewriter.notifyMatchFailure(
          downOp, "L1 and L2 are driven by different routing tensors");
    if (downOp.getHasARowScales())
      return rewriter.notifyMatchFailure(
          downOp, "mega_ffn does not take down-leg row scales");
    int64_t numExperts =
        cast<MO::TensorType>(downOp.getWeight().getType()).getIntDim(0);
    if (numExperts != mlir::ShapedType::kDynamic &&
        numExperts > MegaFFNNvfp4Pattern::kMaxNumExperts)
      return rewriter.notifyMatchFailure(downOp, "num_experts exceeds 128");
    if (!resultTy.getElementType().isBF16())
      return rewriter.notifyMatchFailure(downOp,
                                         "mega_ffn output must be bfloat16");
    int64_t m =
        cast<MO::TensorType>(l1.getHiddenStates().getType()).getIntDim(0);
    if (m == mlir::ShapedType::kDynamic && l1.getMaxTotalM() > 0)
      m = l1.getMaxTotalM();
    if (m == mlir::ShapedType::kDynamic ||
        numExperts == mlir::ShapedType::kDynamic)
      return rewriter.notifyMatchFailure(
          downOp, "mega_ffn needs a static token count (or max_total_m) and "
                  "num_experts to size the arrival_count buffer");

    auto tokensTy = cast<MO::TensorType>(l1.getHiddenStates().getType());
    auto w13Ty = cast<MO::TensorType>(l1.getWeight().getType());
    auto w2Ty = cast<MO::TensorType>(downOp.getWeight().getType());
    auto scalesTy = cast<MO::TensorType>(l1.getAScales().getType());
    if (tokensTy.getRank() != 2 || w13Ty.getRank() != 3 || w2Ty.getRank() != 3)
      return rewriter.notifyMatchFailure(downOp, "unexpected operand ranks");
    std::optional<StringRef> recipe = selectMegaFFNRecipe(
        tokensTy.getDtype(), w13Ty.getDtype(), scalesTy.getDtype(), numExperts,
        w13Ty.getIntDim(1), tokensTy.getIntDim(1), w2Ty.getIntDim(1),
        w2Ty.getIntDim(2), l1.getHasARowScales());
    if (!recipe)
      return rewriter.notifyMatchFailure(downOp,
                                         "no moka recipe for these facts");

    if (!rewriter.addOps({l1, downOp}))
      return rewriter.notifyMatchFailure(
          downOp, "matched ops have inconsistent devices");

    Location loc = downOp.getLoc();
    MLIRContext *ctx = downOp.getContext();
    constexpr int64_t kAtomicPad = 32;
    constexpr int64_t kMinTokenBlock = 8;
    // `moka.mega_ffn_nvfp4` takes two sets of counters, one per kernel it may
    // launch.
    int64_t arrivalCountSize =
        2 * ((m + kMinTokenBlock - 1) / kMinTokenBlock + numExperts + 1) *
        kAtomicPad;
    DType u32 = cast<MO::TensorType>(downOp.getExpertStartIndices().getType())
                    .getDtype();
    auto arrivalTy = MO::BufferType::get(
        MO::TensorType::get(ctx, {arrivalCountSize}, u32, device));
    Value arrivalBuf = rewriter.create<MO::BufferCreateOp>(
        loc, arrivalTy,
        /*initValue=*/
        mlir::IntegerAttr::get(mlir::IntegerType::get(ctx, 32), 0));
    Value inChain = rewriter.create<MO::ChainCreateOp>(loc, ValueRange{});

    SmallVector<Value> operands = {l1.getHiddenStates(),
                                   l1.getWeight(),
                                   l1.getAScales(),
                                   l1.getBScales(),
                                   downOp.getWeight(),
                                   downOp.getBScales(),
                                   downOp.getExpertStartIndices(),
                                   downOp.getExpertIds(),
                                   downOp.getAScaleOffsets(),
                                   l1.getExpertScales(),
                                   downOp.getExpertScales(),
                                   l1.getCInputScales(),
                                   downOp.getEstimatedTotalM(),
                                   l1.getNumActiveExperts(),
                                   arrivalBuf,
                                   inChain};
    SmallVector<NamedAttribute> params = {
        NamedAttribute(l1.getActivationAttrName(),
                       StringAttr::get(ctx, l1.getActivation())),
        NamedAttribute(l1.getSwigluAlphaAttrName(), l1.getSwigluAlpha()),
        NamedAttribute(l1.getSwigluLimitAttrName(), l1.getSwigluLimit()),
        NamedAttribute(l1.getPrefillDynamicClaimAttrName(),
                       BoolAttr::get(ctx, l1.getPrefillDynamicClaim()))};
    replaceWithMokaRecipe(rewriter, downOp, kSymbol, *recipe,
                          TypeRange{resultTy, MO::ChainType::get(ctx)},
                          operands, device, params);
    rewriter.eraseOp(l1);
    return mlir::success();
  }
};

//===----------------------------------------------------------------------===//
// GEMV + Partial RMS Norm Fusion Pattern
//===----------------------------------------------------------------------===//
//
// Pattern: matmul(x, W.T) where x is [M=1, K] and W is [N, K]
//          followed by RMS norm on the first N_normed columns,
//          with the remaining columns passing through unchanged.
//
// Graph pattern detected:
//   %gemv = mo.matmul(%x, %W) [transpose_b = true] : [1, K] x [N, K] -> [1, N]
//   %normed_slice = mo.slice(%gemv) : [1, N] -> [1, N_normed]
//   %normed = mo.composite.reduce.rms_norm(%normed_slice, %gamma, ...)
//       : [1, N_normed]
//   %unnormed_slice = mo.slice(%gemv) : [1, N] -> [1, N - N_normed]
//
// Fused into:
//   %normed, %unnormed = mo.matmul_fused_partial_rms_norm(%x, %W, %gamma, ...)
//
//===----------------------------------------------------------------------===//

struct MatmulFusedPartialRMSNormPattern
    : public MO::DeviceAwareRewritePattern<OpRewritePattern,
                                           MO::Composite::ReduceRMSNormOp> {
  const MOGG::MojoRegistry &registry;
  MatmulFusedPartialRMSNormPattern(MLIRContext *ctx,
                                   const MOGG::MojoRegistry &registry)
      : DeviceAwareRewritePattern(ctx, 2), registry(registry) {}

  LogicalResult
  deviceAwareMatchAndRewrite(MO::Composite::ReduceRMSNormOp rmsNormOp,
                             MO::DeviceAwareRewriter &rewriter) const override {
    auto normedOutputTy = cast<MO::TensorType>(rmsNormOp.getResult().getType());
    DeviceRefAttr device = normedOutputTy.getDeviceRef();
    if (!device)
      return rewriter.notifyMatchFailure(rmsNormOp, "no device");
    StringRef fusedName =
        MO::Composite::MatmulFusedPartialRMSNormOp::getOperationName();
    if (!registry.resolvesKernel(fusedName, device))
      return rewriter.notifyMatchFailure(rmsNormOp,
                                         noKernelMessage(fusedName, device));

    Value rmsInput = rmsNormOp.getInput();
    auto rmsInputSplitOp = rmsInput.getDefiningOp<MO::SplitOp>();
    if (!rmsInputSplitOp) {
      return rewriter.notifyMatchFailure(rmsNormOp,
                                         "RMS norm input is not from a split");
    }

    Value splitInput = rmsInputSplitOp.getInput();
    auto matmulOp = splitInput.getDefiningOp<MO::MatmulOp>();
    if (!matmulOp) {
      return rewriter.notifyMatchFailure(rmsNormOp,
                                         "Split input is not from a matmul");
    }

    if (!matmulOp.getTransposeB()) {
      return rewriter.notifyMatchFailure(
          rmsNormOp, "matmul must have transpose_b=true for fusion");
    }

    // The kernel hardcodes multiply_before_cast=True, so only fuse when
    // the RMS norm has this setting (Gemma-style).
    if (!rmsNormOp.getMultiplyBeforeCast()) {
      return rewriter.notifyMatchFailure(
          rmsNormOp,
          "multiply_before_cast=true required (kernel hardcodes this)");
    }

    auto matmulResultTy = cast<MO::TensorType>(matmulOp.getResult().getType());
    auto matmulShape = matmulResultTy.getIntDims();
    if (matmulShape.size() != 2 || matmulShape[0] != 1) {
      return rewriter.notifyMatchFailure(
          rmsNormOp, "matmul must be GEMV (M=1) for fusion");
    }

    if (rmsInputSplitOp.getNumResults() != 2) {
      return rewriter.notifyMatchFailure(
          rmsNormOp, "split must produce exactly 2 results");
    }

    int64_t axis = normalizeAxis(rmsInputSplitOp.getAxisAttr().getInt(), 2);
    if (axis != 1) {
      return rewriter.notifyMatchFailure(rmsNormOp,
                                         "split must be on the last axis");
    }

    auto splitSizes =
        MO::tryGetConstantIntVector(rmsInputSplitOp.getSplitSizes());
    assert(splitSizes && splitSizes->size() == 2 &&
           "split must have 2 constant sizes");

    if (rmsInput != rmsInputSplitOp.getResult(0)) {
      return rewriter.notifyMatchFailure(
          rmsNormOp, "RMS norm must consume the first split result");
    }

    if (!rmsInputSplitOp.getResult(0).hasOneUse()) {
      return rewriter.notifyMatchFailure(
          rmsNormOp, "normed split result must have exactly one use");
    }

    Value unnormedOutput = rmsInputSplitOp.getResult(1);

    for (Operation *user : matmulOp.getResult().getUsers()) {
      if (user != rmsInputSplitOp) {
        return rewriter.notifyMatchFailure(
            rmsNormOp, "matmul has unexpected user (not the split op)");
      }
    }

    if (!rewriter.addOps({rmsInputSplitOp, matmulOp})) {
      return rewriter.notifyMatchFailure(
          rmsNormOp, "matched ops have inconsistent devices");
    }

    auto normedResultTy = rmsNormOp.getResult().getType();
    auto unnormedResultTy = cast<MO::TensorType>(unnormedOutput.getType());

    // The kernel hardcodes multiply_before_cast=True and transpose_b=True.
    auto fusedOp = rewriter.create<MO::Composite::MatmulFusedPartialRMSNormOp>(
        rmsNormOp->getLoc(), normedResultTy, unnormedResultTy,
        matmulOp.getInputA(), matmulOp.getInputB(), rmsNormOp.getWeight(),
        rmsNormOp.getEpsilon(), rmsNormOp.getWeightOffset());

    // CSE cleans up the unused ops.
    rewriter.replaceAllUsesWith(rmsNormOp.getResult(), fusedOp.getNormed());
    rewriter.replaceAllUsesWith(unnormedOutput, fusedOp.getUnnormed());

    return mlir::success();
  }
};

// Fuse matmuls -> reduce_scatter pattern (with optional residual_add) into a
// single mo.composite.distributed.matmul_reduce_scatter.sum op.
//
// At most one input may carry a residual add (the asymmetric DeepseekV3/
// KimiK2.5 TP+EP pattern). The kernel hardcodes `transpose_b=true` and expects
// each B in [N, K].
//
// Fuses only where a kernel for the composite is registered for the device.
struct FuseMatmulReduceScatterPattern
    : public OpRewritePattern<MO::ReduceScatterSumOp> {
  DeviceRefAttr targetDevice;
  const MOGG::MojoRegistry &registry;
  FuseMatmulReduceScatterPattern(MLIRContext *ctx, DeviceRefAttr targetDevice,
                                 const MOGG::MojoRegistry &registry)
      // This could inherit from DeviceAwareRewritePattern but it trips a
      // single-device assert
      : OpRewritePattern(ctx, 2), targetDevice(targetDevice),
        registry(registry) {}

  LogicalResult matchAndRewrite(MO::ReduceScatterSumOp rsOp,
                                PatternRewriter &rewriter) const override {
    DeviceRefAttr device;
    if (!rsOp.getInputs().empty())
      device = cast<TensorValue>(rsOp.getInputs()[0]).getType().getDeviceRef();
    if (!device)
      device = targetDevice;
    if (!device)
      return rewriter.notifyMatchFailure(rsOp, "no device");
    StringRef fusedName =
        MO::Composite::DistributedMatmulReduceScatterSumOp::getOperationName();
    if (!registry.resolvesKernel(fusedName, device))
      return rewriter.notifyMatchFailure(rsOp,
                                         noKernelMessage(fusedName, device));

    unsigned numDevices = rsOp.getInputs().size();
    if (numDevices == 0)
      return rewriter.notifyMatchFailure(rsOp, "no inputs");
    if (rsOp.getAxis() != 0)
      return rewriter.notifyMatchFailure(rsOp, "axis != 0");
    // Grouped reduce-scatter is not supported yet for the fused kernel.
    if (rsOp.getGroupSizeAttr().getInt() != numDevices)
      return rewriter.notifyMatchFailure(rsOp,
                                         "grouped reduce-scatter not fused");

    // Match each input to the reduce_scatter. Each must come from either a
    // bare matmul or an add(residual, matmul). At most one input may have
    // a residual add.
    llvm::DenseMap<Value, MO::MatmulOp> matmulOps;
    Value residualValue;
    // Index of the input (and thus device) carrying the residual add. Only
    // meaningful when residualValue is set; defaults to 0 otherwise.
    int64_t residualPeer = 0;
    for (auto [idx, in] : llvm::enumerate(rsOp.getInputs())) {
      auto tv = cast<TensorValue>(in);
      if (matchMatmulInput(tv, matmulOps))
        continue;
      // matchAddMatmulInput fails once a residual is claimed, so a second
      // residual-bearing input bails out of fusion.
      if (!matchAddMatmulInput(tv, matmulOps, residualValue))
        return rewriter.notifyMatchFailure(rsOp, "input not matchable");
      // Reached only on the single input that carries the residual.
      residualPeer = static_cast<int64_t>(idx);
    }
    if (matmulOps.size() != numDevices)
      return rewriter.notifyMatchFailure(rsOp, "not all inputs matched");

    llvm::SmallVector<Value> inputsA;
    llvm::SmallVector<Value> inputsB;
    llvm::SmallVector<Type> outputTypes;
    inputsA.reserve(numDevices);
    inputsB.reserve(numDevices);
    outputTypes.reserve(numDevices);
    for (Value in : rsOp.getInputs()) {
      MO::MatmulOp matmul = matmulOps.at(in);
      inputsA.push_back(matmul.getInputA());
      inputsB.push_back(matmul.getInputB());
    }
    for (Value out : rsOp.getOutputs())
      outputTypes.push_back(out.getType());

    // Single residual tensor: the real residual if matched, otherwise a
    // dummy (first matmul result). has_residual indicates whether to use it.
    bool hasResidual = residualValue != nullptr;
    Value residual = hasResidual
                         ? residualValue
                         : matmulOps.at(rsOp.getInputs()[0]).getResult();

    auto fusedOp = MO::Composite::DistributedMatmulReduceScatterSumOp::create(
        rewriter, rsOp.getLoc(),
        /*outputs=*/outputTypes,
        /*outChain=*/rsOp.getOutChain().getType(),
        /*inputsA=*/inputsA,
        /*inputsB=*/inputsB,
        /*residual=*/residual,
        /*has_residual=*/rewriter.getBoolAttr(hasResidual),
        /*residual_peer=*/rewriter.getI64IntegerAttr(residualPeer),
        /*signalBuffers=*/rsOp.getSignalBuffers(),
        /*inChain=*/rsOp.getInChain());

    SmallVector<Value> replacements(fusedOp.getOutputs().begin(),
                                    fusedOp.getOutputs().end());
    replacements.push_back(fusedOp.getOutChain());
    rewriter.replaceOp(rsOp, replacements);
    return mlir::success();
  }

private:
  static bool isValidMatmul(MO::MatmulOp matmul) {
    if (matmul.getPackedB())
      return false;
    if (matmul.getTransposeB())
      return true;
    // MatmulOp::canonicalize doesn't run between rewriter iterations,
    // so transpose_b won't be set. Check NK layout instead, set by
    // MatmulTranspBPattern
    auto bLayout = matmul.getInputB().getType().getLayoutAttr();
    return bLayout && bLayout.getFormat() == "NK";
  }

  static bool matchMatmulInput(TensorValue reduceScatterIn,
                               llvm::DenseMap<Value, MO::MatmulOp> &out) {
    auto matmul = reduceScatterIn.getDefiningOp<MO::MatmulOp>();
    if (!matmul || !isValidMatmul(matmul))
      return false;
    // Single-use: fusing would drop a use otherwise.
    if (!reduceScatterIn.hasOneUse())
      return false;
    out[reduceScatterIn] = matmul;
    return true;
  }

  // Match add(residual, matmul) or add(matmul, residual) feeding the RS.
  static bool matchAddMatmulInput(TensorValue reduceScatterIn,
                                  llvm::DenseMap<Value, MO::MatmulOp> &out,
                                  Value &residualValue) {
    if (residualValue)
      return false; // already claimed.
    auto addOp = reduceScatterIn.getDefiningOp<MO::AddOp>();
    if (!addOp)
      return false;
    if (!reduceScatterIn.hasOneUse())
      return false;
    for (auto [matmulCandidate, residualCandidate] :
         {std::pair{addOp.getLhsInput(), addOp.getRhsInput()},
          std::pair{addOp.getRhsInput(), addOp.getLhsInput()}}) {
      auto matmul = matmulCandidate.getDefiningOp<MO::MatmulOp>();
      if (!matmul || !isValidMatmul(matmul))
        continue;
      if (!matmulCandidate.hasOneUse())
        continue;
      out[reduceScatterIn] = matmul;
      residualValue = residualCandidate;
      return true;
    }
    return false;
  }
};

// Fuses an all-reduce with the add, rms_norm and optional quantize after it,
// or with the sandwich-norm boundary after it.
struct FuseAllReduceSumPattern : public OpRewritePattern<MO::AllReduceSumOp> {
  FuseAllReduceSumPattern(MLIRContext *ctx, DeviceRefAttr targetDeviceRef,
                          const MOGG::MojoRegistry &registry)
      : OpRewritePattern(ctx), targetDeviceRef(targetDeviceRef),
        registry(registry) {}

  LogicalResult matchAndRewrite(MO::AllReduceSumOp op,
                                PatternRewriter &rewriter) const override {
    if (FuseAllReduceAddRMSNormQuantFP8PatternMatcher(op, targetDeviceRef,
                                                      registry, rewriter)
            .apply())
      return success();
    FuseAllReduceRMSNormFusedResidualAddMatcher matcher(op, registry, rewriter);
    return success(matcher.apply() || matcher.movedProducers());
  }

private:
  DeviceRefAttr targetDeviceRef;
  const MOGG::MojoRegistry &registry;
};

// Fuses `mo.parallel { mo.bundled.allreduce.sum }` with the per-device add,
// rms_norm and quantize chains after it.
struct FuseBundledAllReduceSumPattern
    : public OpRewritePattern<MO::BundledAllReduceSumOp> {
  FuseBundledAllReduceSumPattern(MLIRContext *ctx,
                                 const MOGG::MojoRegistry &registry)
      : OpRewritePattern(ctx), registry(registry) {}

  LogicalResult matchAndRewrite(MO::BundledAllReduceSumOp op,
                                PatternRewriter &rewriter) const override {
    return success(FuseParallelBundledAllReduceAddRMSNormQuantFP8PatternMatcher(
                       op, registry, rewriter)
                       .apply());
  }

private:
  const MOGG::MojoRegistry &registry;
};

} // namespace

void populateFusionPatterns(mlir::RewritePatternSet &patterns,
                            PackParamCache &cache,
                            M::DeviceRefAttr targetDeviceRef,
                            const MOGG::MojoRegistry &registry) {
  mlir::MLIRContext *ctx = patterns.getContext();

  patterns.add<FuseAllReduceSumPattern>(ctx, targetDeviceRef, registry);
  patterns.add<FuseBundledAllReduceSumPattern>(ctx, registry);
  // The RoPE and SwiGLU fusions match splits built from sibling slices.
  patterns.add<SliceToSplitPattern</*AllowDynamicStop=*/true>>(ctx);

  patterns.add<MatmulConstBPattern>(ctx, cache, targetDeviceRef);
  patterns.add<ConvConstFilterPattern>(ctx, targetDeviceRef);
  patterns.add<MatmulSwiGLUPattern>(ctx, registry);

  patterns.add<GatherSumPattern, DecomposeSmallReduceAddPattern,
               ConcatZeroAxisPattern, ConvTransposeConstFilterPattern,
               SplitZeroAxisPattern>(ctx);
  patterns.add<RMSNormResidualAddPattern>(ctx, registry);
  patterns.add<MatmulFusedPartialRMSNormPattern>(ctx, registry);
  patterns.add<ReduceLayerNormRopeRaggedPattern, RopeRaggedSplitConcatPattern,
               BatchMatmulAdjBPattern>(ctx);

  patterns.add<MatmulTranspBPattern, ForceMatmulTransposeBForGPU>(
      ctx, targetDeviceRef);
  patterns.add<RMSNormFusedQuantizeDynamicScaledFP8Pattern>(ctx);
  patterns.add<FuseMatmulReduceScatterPattern>(ctx, targetDeviceRef, registry);
}

void populateLateFusionPatterns(mlir::RewritePatternSet &patterns,
                                const MOGG::MojoRegistry &registry,
                                bool enableMegaFFN) {
  mlir::MLIRContext *ctx = patterns.getContext();
  patterns.add<MatmulAddPattern>(ctx, registry);
  if (enableMegaFFN)
    patterns.add<MegaFFNNvfp4Pattern, MokaMegaFFNPattern>(ctx, registry);
}

} // namespace M::MO
