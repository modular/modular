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
// Lowers MO ops into `map` kernels. The views lower to a
// `map.iter.elementwise` expressing their index map explicitly, or to a
// `map.iter.opaque` calling a backend-registered whole-tensor kernel when
// one exists; `mo.mutable.store` to a loop storing into its buffer input.
// Every other lowerable MO op with a registered Mojo kernel becomes either a
// `map.iter.opaque` wrapping a `map.call.opaque` to that kernel (with a
// trivial store epilogue per result), or, for elementwise kernels, a
// `map.iter.elementwise` expressing the loop body explicitly as scalar
// `map.load` / `map.call.elementwise` / `map.store` ops. A reduction monoid
// becomes a `map.iter.rowwise`.
// Contexts, variadics and scalars are materialized after fusion, not here.
//
//===----------------------------------------------------------------------===//

#include "GraphCompiler/Conversion/MOToMAP/MOToMAP.h"
#include "GraphCompiler/Conversion/OperandInference.h"
#include "GraphCompiler/Conversion/ParameterInference.h"
#include "GraphCompiler/MAPDialect/Dialect/MAPOps.h"
#include "GraphCompiler/MODialect/MODialect.h"
#include "GraphCompiler/MODialect/MOInterfaces.h"
#include "GraphCompiler/MODialect/MOOps.h"
#include "GraphCompiler/MODialect/MOUtils.h"
#include "GraphCompiler/MOGGDialect/Analysis/KernelDeclAdaptor.h"
#include "GraphCompiler/MOGGDialect/Analysis/MojoRegistry.h"
#include "GraphCompiler/MOGGDialect/Analysis/Support.h"
#include "GraphCompiler/MOGGDialect/MOGGAttrs.h"
#include "GraphCompiler/MOGGDialect/MOGGOps.h"
#include "GraphCompiler/MOGGDialect/Support/FusionUtils.h"
#include "GraphCompiler/MOSHDialect/MOSHAttrs.h"
#include "Support/ML/TensorShape.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace M;
using namespace mlir;

namespace M::MO {

#define GEN_PASS_DEF_MOTOMAP
#include "GraphCompiler/Conversion/MOToMAP/MOToMAP.h.inc"

namespace {

// The runtime tensor representation caps rank at `kMaxRank`
// (Support/ML/TensorShape.h); `MGP::TensorSpecType::get` asserts above it.
static bool hasLowerableRank(Operation *op) {
  auto rankOk = [](Type t) {
    MO::TensorType tt = MO::dynCastFromTensorLike(t);
    return !tt || tt.getRank() <= static_cast<int64_t>(kMaxRank);
  };
  return llvm::all_of(op->getOperandTypes(), rankOk) &&
         llvm::all_of(op->getResultTypes(), rankOk);
}

bool shouldLower(Operation *op) {
  if (isa<MO::PreservedDuringKernelLowering>(op))
    return false;
  // No MAP form: returns by value. Lowered by MAPToMOGG.
  if (isa<MO::InvokeShapeFuncOp>(op))
    return false;
  Dialect *dialect = op->getDialect();
  if (!dialect || !isa<MO::MODialect>(dialect))
    return false;
  return hasLowerableRank(op);
}

MAP::IterEpilogueOp buildStoreEpilogue(OpBuilder &builder, Location loc,
                                       BlockArgument out) {
  auto outType = cast<MO::TensorType>(out.getType());
  auto indexType = MAP::IndexType::get(builder.getContext(), outType.getRank());

  auto epilogue =
      MAP::IterEpilogueOp::create(builder, loc, out.getType(), ValueRange{out});

  OpBuilder::InsertionGuard guard(builder);
  Block *body = builder.createBlock(&epilogue.getBody());
  BlockArgument val = body->addArgument(outType.getElementType(), loc);
  BlockArgument idx = body->addArgument(indexType, loc);
  BlockArgument cap = body->addArgument(out.getType(), loc);
  builder.setInsertionPointToStart(body);
  MAP::StoreOp::create(builder, loc, /*tensor=*/cap, /*index=*/idx,
                       /*value=*/val);
  return epilogue;
}

MAP::IterPrologueOp buildLoadPrologue(OpBuilder &builder, Location loc,
                                      Value in) {
  auto inType = cast<MO::TensorType>(in.getType());
  auto indexType = MAP::IndexType::get(builder.getContext(), inType.getRank());

  auto prologue =
      MAP::IterPrologueOp::create(builder, loc, in.getType(), ValueRange{in});

  OpBuilder::InsertionGuard guard(builder);
  Block *body = builder.createBlock(&prologue.getBody());
  BlockArgument idx = body->addArgument(indexType, loc);
  BlockArgument cap = body->addArgument(in.getType(), loc);
  builder.setInsertionPointToStart(body);
  Value loaded = MAP::LoadOp::create(builder, loc, inType.getElementType(),
                                     /*tensor=*/cap, /*index=*/idx);
  MAP::YieldOp::create(builder, loc, loaded);
  return prologue;
}

// Effects for the replacing kernel to carry, instead of the conservative
// "unknown" default.
std::pair<bool, bool> getReadWriteEffects(Operation *op) {
  auto memEffectOp = dyn_cast<MemoryEffectOpInterface>(op);
  if (!memEffectOp)
    return {false, false};
  return {memEffectOp.hasEffect<MemoryEffects::Read>(),
          memEffectOp.hasEffect<MemoryEffects::Write>()};
}

template <typename OpT>
void stampAsyncLaunch(OpT iterOp, Operation *srcOp) {
  iterOp.setDispatch(MO::kernelRequiresSyncLaunch(srcOp)
                         ? MOGG::DispatchKind::Immediate
                         : MOGG::DispatchKind::Deferred);
}

// Creates the workspace buffer that the kernel's `execute` function requests,
// with the size that its `workspace_size` function returns for the types of the
// tensor operands of `op` and the kernel parameters `params`. Returns null when
// the kernel requests none.
FailureOr<Value>
createWorkspaceBuffer(OpBuilder &builder, Operation *op,
                      const MOGG::KernelDeclAdaptor &adaptor,
                      const MOGG::KernelDeclOperandMapping &mapping,
                      DeviceRefAttr device, DictionaryAttr params) {
  if (!adaptor.executeFunction->hasWorkspaceArgument())
    return Value();

  auto graph = op->getParentOfType<MO::GraphOp>();
  if (!graph) {
    op->emitOpError("MOToMAP: a kernel with a workspace buffer must be in a "
                    "mo.graph, which declares the size of the buffer");
    return failure();
  }

  MLIRContext *ctx = op->getContext();
  Location loc = op->getLoc();

  SmallVector<Attribute> inputTypes;
  for (const auto &[idx, arg] : mapping.operandMapping)
    if (arg.isTensorType())
      inputTypes.push_back(TypeAttr::get(
          MO::dynCastFromTensorLike(op->getOperand(idx).getType())));

  KGEN::ParamDeclAttr size = graph.getNewDimParam("workspace_size");
  MOGG::InvokeWorkspaceSizeOp::create(
      builder, loc,
      FlatSymbolRefAttr::get(ctx, adaptor.fullyResolvedName.strref()),
      KGEN::ParamDeclArrayAttr::get(ctx, {size}),
      builder.getArrayAttr(inputTypes), params.empty() ? nullptr : params);

  auto shape = MOSH::ShapeAttr::get({KGEN::ParamDeclRefAttr::get(size)},
                                    MOSH::ShapeType::get(ctx));
  auto bufferType = MO::BufferType::get(shape, DType(DType::ui8), device,
                                        /*metadata=*/DictionaryAttr());
  return MO::BufferCreateOp::create(builder, loc, bufferType).getResult();
}

// Lowers `op` to a `map.iter.opaque` wrapping a `map.call.opaque` to its
// kernel. The kernel must have an `execute` function, and `op`'s operands
// must map onto it.
FailureOr<Operation *> lowerToOpaque(Operation *op,
                                     const MOGG::KernelDeclAdaptor &adaptor) {
  if (!adaptor.executeFunction) {
    op->emitOpError("MOToMAP: kernel has no execute function");
    return failure();
  }

  ErrorOr<MOGG::KernelDeclOperandMapping> mapping =
      MOGG::mapMOOpToKernelImplementation(op, *adaptor.executeFunction);
  if (mapping.isError()) {
    op->emitOpError("MOToMAP: failed to map operands to kernel: ")
        << mapping.getError();
    return failure();
  }

  llvm::DenseMap<uint64_t, bool> inputFusible;
  for (const auto &[idx, arg] : mapping->operandMapping)
    inputFusible[idx] = arg.isFusedTensorType();

  llvm::DenseMap<uint64_t, bool> outputFusible;
  for (const auto &[idx, arg] : mapping->resultMapping)
    outputFusible[idx] = arg.isFusedTensorType();

  OpBuilder builder(op);
  Location loc = op->getLoc();

  // A mutating op's chain is its last operand and last result.
  // `map.iter.opaque` threads it through `$inputChain` and a trailing result,
  // and keeps it out of the body: no kernel's `execute` reads it.
  ValueRange operands = op->getOperands();
  bool hasInputChain =
      !operands.empty() && isa<MO::ChainType>(operands.back().getType());
  Value inputChain = hasInputChain ? operands.back() : Value();
  ValueRange nonChainOperands = hasInputChain ? operands.drop_back() : operands;

  // A collective executes on several devices, on which getDeviceOrDefaultAny
  // asserts. Take the first; the label only picks host or GPU codegen.
  // TODO(GEX-2278): carry all of them.
  DeviceRefAttr device;
  if (auto hasDevice = dyn_cast<MO::MOHasDeviceInterface>(op)) {
    SmallVector<DeviceRefAttr> devices = hasDevice.getExecutionDevices();
    if (!devices.empty())
      device = devices.front();
  }
  if (!device)
    device = MO::getDeviceOrDefaultAny(op);

  DictionaryAttr params = inferParameters(op, builder);

  FailureOr<Value> workspace =
      createWorkspaceBuffer(builder, op, adaptor, *mapping, device, params);
  if (failed(workspace))
    return failure();

  // The workspace buffer follows the operands, as the `Workspace` argument does
  // in the kernel's signature.
  SmallVector<Value> inputs(nonChainOperands);
  if (*workspace)
    inputs.push_back(*workspace);

  TypeRange resultTypes = op->getResultTypes();

  auto opaque =
      MAP::IterOpaqueOp::create(builder, loc, resultTypes, inputs, inputChain,
                                /*fusionInfo=*/Attribute());
  opaque.setDeviceRef(device);
  opaque.setFusionInfoAttr(
      MOGG::FusionInfoAttr::get(op->getContext(), MOGG::createFusionLeaf(op)));
  auto [hasReadEffect, hasWriteEffect] = getReadWriteEffects(op);
  opaque.setHasReadEffect(hasReadEffect);
  opaque.setHasWriteEffect(hasWriteEffect);
  stampAsyncLaunch(opaque, op);

  // Body block args shadow the non-chain inputs then the non-chain outputs.
  Block *body = builder.createBlock(&opaque.getBody());
  SmallVector<BlockArgument> ins;
  for (Value operand : nonChainOperands)
    ins.push_back(body->addArgument(operand.getType(), loc));
  Value workspaceArg;
  if (*workspace)
    workspaceArg = body->addArgument(workspace->getType(), loc);
  SmallVector<BlockArgument> outs;
  for (Type resultType : resultTypes) {
    if (isa<MO::ChainType>(resultType))
      continue;
    outs.push_back(body->addArgument(resultType, loc));
  }

  builder.setInsertionPointToStart(body);
  SmallVector<Value> callInputs;
  for (auto [idx, operand] : llvm::enumerate(ins)) {
    if (!inputFusible.lookup(idx)) {
      callInputs.push_back(operand);
      continue;
    }
    if (!isa<MO::TensorType>(operand.getType())) {
      op->emitOpError(
          "MOToMAP: input fusion is only supported for tensor operands");
      return failure();
    }
    callInputs.push_back(buildLoadPrologue(builder, loc, operand).getResult());
  }
  if (workspaceArg)
    callInputs.push_back(workspaceArg);

  SmallVector<Value> callOutputs;
  for (auto [idx, out] : llvm::enumerate(outs)) {
    if (!outputFusible.lookup(idx)) {
      callOutputs.push_back(out);
      continue;
    }
    if (!isa<MO::TensorType>(out.getType())) {
      op->emitOpError(
          "MOToMAP: output fusion is only supported for tensor results");
      return failure();
    }
    callOutputs.push_back(buildStoreEpilogue(builder, loc, out).getResult());
  }

  builder.setInsertionPointToEnd(body);
  auto callOp = MAP::CallOpaqueOp::create(
      builder, loc,
      FlatSymbolRefAttr::get(op->getContext(),
                             adaptor.fullyResolvedName.strref()),
      adaptor.registeredOpName, params,
      /*inputs=*/callInputs,
      /*outputs=*/callOutputs);
  // Needed later to split the flat operands back into equal-length variadic
  // groups (e.g. a bundled collective's N peers and N signal buffers).
  callOp.setHasSameVariadicOperandSize(
      isa<MO::SameVariadicOperandSizeInterface>(op));

  op->replaceAllUsesWith(opaque.getResults());
  op->erase();
  return opaque.getOperation();
}

// Lowers an elementwise MO op to a `map.iter.elementwise` expressing its loop
// body explicitly: one `map.load` per input, a `map.call.elementwise` call
// to the kernel's scalar function, and a `map.store` into the output, all
// indexed by the op's `map.index<N>` block argument.
LogicalResult
lowerElementwiseToForeach(Operation *op,
                          const MOGG::KernelDeclAdaptor &adaptor) {
  if (op->getNumResults() != 1)
    return op->emitOpError(
        "MOToMAP: elementwise op must have exactly one result");

  auto resultTensorTy = dyn_cast<MO::TensorType>(op->getResult(0).getType());
  if (!resultTensorTy)
    return op->emitOpError("MOToMAP: elementwise op result must be !mo.tensor");

  MLIRContext *ctx = op->getContext();
  Location loc = op->getLoc();
  OpBuilder builder(op);

  MOSH::ShapeAttr shapeAttr = resultTensorTy.getShape();
  unsigned rank = static_cast<unsigned>(shapeAttr.getRank());
  Type elemTy = resultTensorTy.getElementType();

  auto foreachOp = MAP::IterElementwiseOp::create(
      builder, loc,
      /*resultTypes=*/SmallVector<Type>{resultTensorTy},
      /*shape=*/shapeAttr,
      /*inputs=*/op->getOperands(),
      /*chain=*/Value(),
      /*fusionInfo=*/
      MOGG::FusionInfoAttr::get(ctx, MOGG::createFusionLeaf(op)));
  stampAsyncLaunch(foreachOp, op);

  // Body block args: [input tensors..., output tensor, map.index<rank>].
  Block *body = &foreachOp.getBody().emplaceBlock();
  for (Value operand : op->getOperands())
    body->addArgument(operand.getType(), loc);
  body->addArgument(resultTensorTy, loc);
  body->addArgument(MAP::IndexType::get(ctx, rank), loc);

  OpBuilder bodyBuilder = OpBuilder::atBlockEnd(body);
  BlockArgument idxArg = body->getArguments().back();

  SmallVector<Value> scalarLoads;
  for (auto [i, operand] : llvm::enumerate(op->getOperands())) {
    BlockArgument inputArg = body->getArgument(i);
    auto inputTensorTy = cast<MO::TensorType>(operand.getType());
    Value loaded = MAP::LoadOp::create(
        bodyBuilder, loc, inputTensorTy.getElementType(), inputArg, idxArg);
    scalarLoads.push_back(loaded);
  }

  auto kernelSymbol =
      FlatSymbolRefAttr::get(ctx, adaptor.fullyResolvedName.strref());
  DictionaryAttr params = inferParameters(op, builder);
  if (params.empty())
    params = nullptr;
  Value scalar = MAP::CallElementwiseOp::create(
      bodyBuilder, loc, elemTy, kernelSymbol, params, scalarLoads);

  BlockArgument outputArg =
      body->getArgument(static_cast<unsigned>(op->getNumOperands()));
  MAP::StoreOp::create(bodyBuilder, loc, outputArg, idxArg, scalar);

  op->replaceAllUsesWith(foreachOp.getResults());
  op->erase();
  return success();
}

// Lowers mo.mutable.store to a map.iter.elementwise that `map.store`s directly
// into its buffer input and threads a chain in and out. Its elementwise
// function is a scalar identity (gather_scatter.mojo's MutableStore).
// Special-cased by identity, as there is no generic mechanism (GEX-2360).
LogicalResult
lowerMutableStoreToForeach(MO::MutableStoreOp op,
                           const MOGG::KernelDeclAdaptor &adaptor) {
  MLIRContext *ctx = op->getContext();
  Location loc = op->getLoc();
  OpBuilder builder(op);

  MO::TensorType bufferAsTensorTy = op.getInBuffer().getType().toTensorType();
  MOSH::ShapeAttr shapeAttr = bufferAsTensorTy.getShape();
  unsigned rank = static_cast<unsigned>(shapeAttr.getRank());
  Type elemTy = bufferAsTensorTy.getElementType();

  auto [hasReadEffect, hasWriteEffect] = getReadWriteEffects(op);

  auto foreachOp = MAP::IterElementwiseOp::create(
      builder, loc,
      /*resultTypes=*/SmallVector<Type>{MO::ChainType::get(ctx)},
      /*shape=*/shapeAttr,
      /*inputs=*/ValueRange{op.getInTensor(), op.getInBuffer()},
      /*chain=*/op.getInChain(),
      /*fusionInfo=*/
      MOGG::FusionInfoAttr::get(ctx, MOGG::createFusionLeaf(op)),
      /*hasReadEffect=*/hasReadEffect,
      /*hasWriteEffect=*/hasWriteEffect);
  stampAsyncLaunch(foreachOp, op);

  // Body block args: [tensor value, buffer, map.index<rank>]; the buffer is
  // the store target.
  Block *body = &foreachOp.getBody().emplaceBlock();
  BlockArgument valueArg = body->addArgument(op.getInTensor().getType(), loc);
  BlockArgument bufferArg = body->addArgument(op.getInBuffer().getType(), loc);
  BlockArgument idxArg = body->addArgument(MAP::IndexType::get(ctx, rank), loc);

  OpBuilder bodyBuilder = OpBuilder::atBlockEnd(body);
  Value loaded =
      MAP::LoadOp::create(bodyBuilder, loc, elemTy, valueArg, idxArg);

  auto kernelSymbol =
      FlatSymbolRefAttr::get(ctx, adaptor.fullyResolvedName.strref());
  DictionaryAttr params = inferParameters(op, builder);
  if (params.empty())
    params = nullptr;
  Value scalar = MAP::CallElementwiseOp::create(
      bodyBuilder, loc, elemTy, kernelSymbol, params, ValueRange{loaded});

  MAP::StoreOp::create(bodyBuilder, loc, bufferArg, idxArg, scalar);

  op->replaceAllUsesWith(foreachOp.getResults());
  op->erase();
  return success();
}

// Lowers mo.slice to a map.iter.elementwise over the *output* shape (the "pull"
// model): the body computes the input index via map.index.slice, loads, and
// stores unchanged.
LogicalResult lowerSliceToForeach(MO::SliceOp op) {
  MLIRContext *ctx = op->getContext();
  Location loc = op->getLoc();
  OpBuilder builder(op);

  auto inputTy = cast<MO::TensorType>(op.getInput().getType());
  auto outputTy = cast<MO::TensorType>(op.getResult().getType());
  MOSH::ShapeAttr inShape = inputTy.getShape();
  MOSH::ShapeAttr outShape = outputTy.getShape();
  if (inShape.getRank() != outShape.getRank())
    return op->emitOpError("MOToMAP: slice must preserve rank");
  int64_t rank = outShape.getRank();

  // MO tracks constness per tensor, not per dimension.
  auto boundsOrDynamic = [&](Value v) {
    if (auto constVec = MO::tryGetConstantIntVector(cast<MO::TensorValue>(v)))
      return mlir::DenseI64ArrayAttr::get(ctx, *constVec);
    return mlir::DenseI64ArrayAttr::get(
        ctx, SmallVector<int64_t>(rank, ShapedType::kDynamic));
  };

  SmallVector<int64_t> inDims = inShape.getIntDims();
  SmallVector<int64_t> starts(boundsOrDynamic(op.getStart()).asArrayRef());
  SmallVector<int64_t> stops(boundsOrDynamic(op.getStop()).asArrayRef());
  SmallVector<int64_t> steps(boundsOrDynamic(op.getStep()).asArrayRef());

  // Normalize Python-style negative and out-of-range bounds, matching
  // materializeSliceShape's clamp.
  for (int64_t i = 0; i < rank; ++i) {
    if (ShapedType::isDynamic(inDims[i]) || ShapedType::isDynamic(steps[i]) ||
        steps[i] == 0)
      continue;
    int64_t dim = inDims[i];
    // A reverse slice walks down to -1, so it clamps one below the forward
    // range.
    int64_t lo = steps[i] > 0 ? 0 : -1;
    int64_t hi = steps[i] > 0 ? dim : dim - 1;
    auto normalize = [&](int64_t v) {
      if (ShapedType::isDynamic(v))
        return v;
      return std::clamp<int64_t>(v < 0 ? v + dim : v, lo, hi);
    };
    starts[i] = normalize(starts[i]);
    stops[i] = normalize(stops[i]);
  }

  // Verify first: `get` asserts on a rejected spec.
  auto emitSliceError = [&] { return op->emitOpError("MOToMAP: "); };
  if (failed(MAP::SliceSpecAttr::verify(
          emitSliceError, MAP::ViewSignatureAttr::get(ctx, inShape, outShape),
          mlir::DenseI64ArrayAttr::get(ctx, starts),
          mlir::DenseI64ArrayAttr::get(ctx, stops),
          mlir::DenseI64ArrayAttr::get(ctx, steps))))
    return failure();

  auto spec =
      MAP::SliceSpecAttr::get(ctx, inShape, outShape, starts, stops, steps);

  auto foreachOp = MAP::IterElementwiseOp::create(
      builder, loc,
      /*resultTypes=*/SmallVector<Type>{outputTy},
      /*shape=*/outShape,
      /*inputs=*/op->getOperands(),
      /*chain=*/Value(),
      /*fusionInfo=*/
      MOGG::FusionInfoAttr::get(ctx, MOGG::createFusionLeaf(op)));
  stampAsyncLaunch(foreachOp, op);

  // Body block args: [input, start, stop, step, output, map.index<rank>].
  Block *body = &foreachOp.getBody().emplaceBlock();
  for (Value operand : op->getOperands())
    body->addArgument(operand.getType(), loc);
  body->addArgument(outputTy, loc);
  BlockArgument idxArg = body->addArgument(MAP::IndexType::get(ctx, rank), loc);

  OpBuilder bodyBuilder = OpBuilder::atBlockEnd(body);
  BlockArgument inputArg = body->getArgument(0);
  BlockArgument startsArg = body->getArgument(1);
  BlockArgument stopsArg = body->getArgument(2);
  BlockArgument stepsArg = body->getArgument(3);
  BlockArgument outputArg = body->getArgument(4);

  Value innerIdx = MAP::SliceIndexOp::create(
      bodyBuilder, loc, MAP::IndexType::get(ctx, rank), spec, idxArg, startsArg,
      stopsArg, stepsArg);
  Value loaded = MAP::LoadOp::create(
      bodyBuilder, loc, outputTy.getElementType(), inputArg, innerIdx);
  MAP::StoreOp::create(bodyBuilder, loc, outputArg, idxArg, loaded);

  op->replaceAllUsesWith(foreachOp.getResults());
  op->erase();
  return success();
}

// Lowers mo.static.slice like lowerSliceToForeach, via map.index.static.slice.
// The loop reads the sliced tensor alone.
LogicalResult lowerStaticSliceToForeach(MO::Static::SliceOp op) {
  MLIRContext *ctx = op->getContext();
  Location loc = op->getLoc();
  OpBuilder builder(op);

  auto inputTy = cast<MO::TensorType>(op.getInput().getType());
  auto outputTy = cast<MO::TensorType>(op.getResult().getType());
  MOSH::ShapeAttr outShape = outputTy.getShape();
  int64_t rank = outShape.getRank();

  // A slice spec marks a bound read at runtime with this value.
  for (ArrayRef<int64_t> bounds : {op.getStarts(), op.getSteps()})
    if (llvm::is_contained(bounds, ShapedType::kDynamic))
      return op.emitOpError("MOToMAP: a start or step of ")
             << ShapedType::kDynamic << " is not supported";

  MAP::SliceSpecAttr spec = MAP::getStaticSliceSpec(
      [&] { return op->emitOpError("MOToMAP: "); }, inputTy.getShape(),
      outShape, op.getStarts(), op.getSteps());
  if (!spec)
    return failure();

  auto foreachOp = MAP::IterElementwiseOp::create(
      builder, loc,
      /*resultTypes=*/SmallVector<Type>{outputTy},
      /*shape=*/outShape,
      /*inputs=*/op->getOperands(),
      /*chain=*/Value(),
      /*fusionInfo=*/
      MOGG::FusionInfoAttr::get(ctx, MOGG::createFusionLeaf(op)));
  stampAsyncLaunch(foreachOp, op);

  // Body block args: [input, output, map.index<rank>].
  Block *body = &foreachOp.getBody().emplaceBlock();
  BlockArgument inputArg = body->addArgument(inputTy, loc);
  BlockArgument outputArg = body->addArgument(outputTy, loc);
  Type indexTy = MAP::IndexType::get(ctx, rank);
  BlockArgument idxArg = body->addArgument(indexTy, loc);

  OpBuilder bodyBuilder = OpBuilder::atBlockEnd(body);
  Value innerIdx =
      MAP::StaticSliceIndexOp::create(bodyBuilder, loc, indexTy, spec, idxArg);
  Value loaded = MAP::LoadOp::create(
      bodyBuilder, loc, outputTy.getElementType(), inputArg, innerIdx);
  MAP::StoreOp::create(bodyBuilder, loc, outputArg, idxArg, loaded);

  op->replaceAllUsesWith(foreachOp.getResults());
  op->erase();
  return success();
}

// Lowers mo.concat to a map.iter.elementwise over the output shape: the body
// reads each element from the one input holding it, through a
// map.index.concat.select whose region per input loads at the rebased index,
// and stores it unchanged. The concat is then a view like a slice, which
// producers fuse into and which fuses into its readers.
LogicalResult lowerConcatToForeach(MO::ConcatOp op) {
  MLIRContext *ctx = op->getContext();
  Location loc = op->getLoc();
  OpBuilder builder(op);

  auto outputTy = cast<MO::TensorType>(op.getResult().getType());
  int64_t rank = outputTy.getShape().getRank();
  int64_t axis = op.getAxisAttr().getInt();
  if (axis < 0)
    axis += rank;

  SmallVector<MOSH::ShapeAttr> inShapes;
  for (Value input : op.getInputs())
    inShapes.push_back(cast<MO::TensorType>(input.getType()).getShape());

  // Verify first: `get` asserts on a rejected spec.
  auto emitConcatError = [&] { return op->emitOpError("MOToMAP: "); };
  if (failed(MAP::ConcatSpecAttr::verify(emitConcatError, inShapes,
                                         outputTy.getShape(), axis)))
    return failure();
  auto spec =
      MAP::ConcatSpecAttr::get(ctx, inShapes, outputTy.getShape(), axis);

  auto foreachOp = MAP::IterElementwiseOp::create(
      builder, loc,
      /*resultTypes=*/SmallVector<Type>{outputTy},
      /*shape=*/outputTy.getShape(),
      /*inputs=*/op.getInputs(),
      /*chain=*/Value(),
      /*fusionInfo=*/
      MOGG::FusionInfoAttr::get(ctx, MOGG::createFusionLeaf(op)));
  stampAsyncLaunch(foreachOp, op);

  // Body block args: [inputs..., output, map.index<rank>].
  Block *body = &foreachOp.getBody().emplaceBlock();
  for (Value input : op.getInputs())
    body->addArgument(input.getType(), loc);
  BlockArgument outputArg = body->addArgument(outputTy, loc);
  auto indexTy = MAP::IndexType::get(ctx, rank);
  BlockArgument idxArg = body->addArgument(indexTy, loc);

  OpBuilder bodyBuilder = OpBuilder::atBlockEnd(body);
  auto select = MAP::ConcatSelectOp::create(
      bodyBuilder, loc, outputTy.getElementType(), spec, idxArg,
      /*inputsCount=*/op.getInputs().size());
  for (auto [r, region] : llvm::enumerate(select.getInputs())) {
    Block *regionBody = bodyBuilder.createBlock(&region, {}, {indexTy}, {loc});
    OpBuilder regionBuilder = OpBuilder::atBlockEnd(regionBody);
    Value loaded =
        MAP::LoadOp::create(regionBuilder, loc, outputTy.getElementType(),
                            body->getArgument(r), regionBody->getArgument(0));
    MAP::YieldOp::create(regionBuilder, loc, loaded);
  }
  bodyBuilder.setInsertionPointAfter(select);
  MAP::StoreOp::create(bodyBuilder, loc, outputArg, idxArg, select.getResult());

  op->replaceAllUsesWith(foreachOp.getResults());
  op->erase();
  return success();
}

// Lowers mo.static.broadcast_to like lowerSliceToForeach, via
// map.index.broadcast. Broadcast can add rank, so the load index rank may
// differ from the loop's.
LogicalResult lowerBroadcastToForeach(Static::BroadcastToOp op) {
  MLIRContext *ctx = op->getContext();
  Location loc = op->getLoc();
  OpBuilder builder(op);

  auto inputTy = cast<MO::TensorType>(op.getInput().getType());
  auto outputTy = cast<MO::TensorType>(op.getResult().getType());
  MOSH::ShapeAttr inShape = inputTy.getShape();
  MOSH::ShapeAttr outShape = outputTy.getShape();
  if (inShape.getRank() > outShape.getRank())
    return op->emitOpError("MOToMAP: broadcast cannot reduce rank");
  int64_t inRank = inShape.getRank();
  int64_t outRank = outShape.getRank();

  auto spec = MAP::BroadcastSpecAttr::get(
      ctx, MAP::ViewSignatureAttr::get(ctx, inShape, outShape));

  auto foreachOp = MAP::IterElementwiseOp::create(
      builder, loc,
      /*resultTypes=*/SmallVector<Type>{outputTy},
      /*shape=*/outShape,
      /*inputs=*/op->getOperands(),
      /*chain=*/Value(),
      /*fusionInfo=*/
      MOGG::FusionInfoAttr::get(ctx, MOGG::createFusionLeaf(op)));
  stampAsyncLaunch(foreachOp, op);

  // Body block args: [input, output, map.index<outRank>].
  Block *body = &foreachOp.getBody().emplaceBlock();
  for (Value operand : op->getOperands())
    body->addArgument(operand.getType(), loc);
  body->addArgument(outputTy, loc);
  BlockArgument idxArg =
      body->addArgument(MAP::IndexType::get(ctx, outRank), loc);

  OpBuilder bodyBuilder = OpBuilder::atBlockEnd(body);
  BlockArgument inputArg = body->getArgument(0);
  BlockArgument outputArg = body->getArgument(1);

  Value innerIdx = MAP::BroadcastIndexOp::create(
      bodyBuilder, loc, MAP::IndexType::get(ctx, inRank), spec, idxArg);
  Value loaded = MAP::LoadOp::create(
      bodyBuilder, loc, outputTy.getElementType(), inputArg, innerIdx);
  MAP::StoreOp::create(bodyBuilder, loc, outputArg, idxArg, loaded);

  op->replaceAllUsesWith(foreachOp.getResults());
  op->erase();
  return success();
}

// Lowers mo.static.reshape like lowerSliceToForeach, via map.index.reshape.
// Rank may change in either direction.
LogicalResult lowerReshapeToForeach(MO::Static::ReshapeOp op) {
  MLIRContext *ctx = op->getContext();
  Location loc = op->getLoc();
  OpBuilder builder(op);

  auto inputTy = cast<MO::TensorType>(op.getInput().getType());
  auto outputTy = cast<MO::TensorType>(op.getResult().getType());
  MOSH::ShapeAttr inShape = inputTy.getShape();
  MOSH::ShapeAttr outShape = outputTy.getShape();
  int64_t inRank = inShape.getRank();
  int64_t outRank = outShape.getRank();

  auto spec = MAP::ReshapeSpecAttr::get(
      ctx, MAP::ViewSignatureAttr::get(ctx, inShape, outShape));

  auto foreachOp = MAP::IterElementwiseOp::create(
      builder, loc,
      /*resultTypes=*/SmallVector<Type>{outputTy},
      /*shape=*/outShape,
      /*inputs=*/op->getOperands(),
      /*chain=*/Value(),
      /*fusionInfo=*/
      MOGG::FusionInfoAttr::get(ctx, MOGG::createFusionLeaf(op)));
  stampAsyncLaunch(foreachOp, op);

  // Body block args: [input, output, map.index<outRank>].
  Block *body = &foreachOp.getBody().emplaceBlock();
  for (Value operand : op->getOperands())
    body->addArgument(operand.getType(), loc);
  body->addArgument(outputTy, loc);
  BlockArgument idxArg =
      body->addArgument(MAP::IndexType::get(ctx, outRank), loc);

  OpBuilder bodyBuilder = OpBuilder::atBlockEnd(body);
  BlockArgument inputArg = body->getArgument(0);
  BlockArgument outputArg = body->getArgument(1);

  Value innerIdx = MAP::ReshapeIndexOp::create(
      bodyBuilder, loc, MAP::IndexType::get(ctx, inRank), spec, idxArg);
  Value loaded = MAP::LoadOp::create(
      bodyBuilder, loc, outputTy.getElementType(), inputArg, innerIdx);
  MAP::StoreOp::create(bodyBuilder, loc, outputArg, idxArg, loaded);

  op->replaceAllUsesWith(foreachOp.getResults());
  op->erase();
  return success();
}

// Lowers mo.transpose like lowerSliceToForeach, via map.index.transpose. The
// perm is a runtime operand, also baked into `spec` when constant; otherwise
// (the eager interpreter's one-graph-per-op transpose) `spec` is all-dynamic.
LogicalResult lowerTransposeToForeach(MO::TransposeOp op) {
  MLIRContext *ctx = op->getContext();
  Location loc = op->getLoc();
  OpBuilder builder(op);

  auto inputTy = cast<MO::TensorType>(op.getInput().getType());
  auto outputTy = cast<MO::TensorType>(op.getResult().getType());
  MOSH::ShapeAttr inShape = inputTy.getShape();
  MOSH::ShapeAttr outShape = outputTy.getShape();
  if (inShape.getRank() != outShape.getRank())
    return op->emitOpError("MOToMAP: transpose must preserve rank");
  int64_t rank = outShape.getRank();

  auto permAttr = mlir::DenseI64ArrayAttr::get(
      ctx, SmallVector<int64_t>(rank, ShapedType::kDynamic));
  if (auto permVec =
          MO::tryGetConstantIntVector(cast<MO::TensorValue>(op.getPerm())))
    permAttr = mlir::DenseI64ArrayAttr::get(ctx, *permVec);

  auto spec = MAP::TransposeSpecAttr::get(
      ctx, MAP::ViewSignatureAttr::get(ctx, inShape, outShape), permAttr);

  auto foreachOp = MAP::IterElementwiseOp::create(
      builder, loc,
      /*resultTypes=*/SmallVector<Type>{outputTy},
      /*shape=*/outShape,
      /*inputs=*/op->getOperands(),
      /*chain=*/Value(),
      /*fusionInfo=*/
      MOGG::FusionInfoAttr::get(ctx, MOGG::createFusionLeaf(op)));
  stampAsyncLaunch(foreachOp, op);

  // Body block args: [input, perm, output, map.index<rank>].
  Block *body = &foreachOp.getBody().emplaceBlock();
  for (Value operand : op->getOperands())
    body->addArgument(operand.getType(), loc);
  body->addArgument(outputTy, loc);
  BlockArgument idxArg = body->addArgument(MAP::IndexType::get(ctx, rank), loc);

  OpBuilder bodyBuilder = OpBuilder::atBlockEnd(body);
  BlockArgument inputArg = body->getArgument(0);
  BlockArgument permArg = body->getArgument(1);
  BlockArgument outputArg = body->getArgument(2);

  // A constant perm is read at compile time, so the view doesn't take it, and
  // canonicalization drops the loop's unused input.
  Value permutations =
      llvm::none_of(permAttr.asArrayRef(), ShapedType::isDynamic)
          ? Value()
          : Value(permArg);
  Value innerIdx = MAP::TransposeIndexOp::create(bodyBuilder, loc,
                                                 MAP::IndexType::get(ctx, rank),
                                                 spec, idxArg, permutations);
  Value loaded = MAP::LoadOp::create(
      bodyBuilder, loc, outputTy.getElementType(), inputArg, innerIdx);
  MAP::StoreOp::create(bodyBuilder, loc, outputArg, idxArg, loaded);

  op->replaceAllUsesWith(foreachOp.getResults());
  op->erase();
  return success();
}

// The element types of the monoid fields `op` folds into; its results are the
// last ones.
SmallVector<Type> getFoldTypes(Operation *op) {
  if (auto reduction = dyn_cast<MO::Reduction>(op))
    return reduction.getFoldTypes();
  return llvm::map_to_vector(op->getResultTypes(), [](Type type) -> Type {
    return cast<MO::TensorType>(type).getElementType();
  });
}

// Lowers a reduction monoid to a `map.iter.rowwise`: one fold over the input,
// then a per-row store of each result field. Expects a verified reduction.
LogicalResult lowerReductionToRowwise(Operation *op,
                                      const MOGG::KernelDeclAdaptor &adaptor) {
  ErrorOr<int64_t> axis =
      MO::getReductionAxis(op->getOperand(0), op->getResultTypes());
  if (axis.isError())
    return op->emitOpError("MOToMAP: reduction ") << axis.getError();

  MLIRContext *ctx = op->getContext();
  Location loc = op->getLoc();
  OpBuilder builder(op);

  Value input = op->getOperand(0);
  auto inputTy = cast<MO::TensorType>(input.getType());
  MOSH::ShapeAttr shapeAttr = inputTy.getShape();
  auto indexTy = MAP::IndexType::get(ctx, shapeAttr.getRank());

  auto rowwiseOp = MAP::IterRowwiseOp::create(
      builder, loc, op->getResultTypes(), shapeAttr,
      builder.getI64IntegerAttr(*axis), ValueRange{input},
      /*chain=*/Value(),
      MOGG::FusionInfoAttr::get(ctx, MOGG::createFusionLeaf(op)));
  stampAsyncLaunch(rowwiseOp, op);

  // Body block args: [input, outputs..., row].
  Block *body = &rowwiseOp.getBody().emplaceBlock();
  BlockArgument inputArg = body->addArgument(inputTy, loc);
  SmallVector<BlockArgument> outputArgs;
  for (Type resultTy : op->getResultTypes())
    outputArgs.push_back(body->addArgument(resultTy, loc));
  BlockArgument rowArg = body->addArgument(indexTy, loc);

  OpBuilder bodyBuilder = OpBuilder::atBlockEnd(body);
  auto reduceOp = MAP::IterReduceOp::create(
      bodyBuilder, loc, getFoldTypes(op),
      FlatSymbolRefAttr::get(ctx, adaptor.fullyResolvedName.strref()));
  {
    OpBuilder::InsertionGuard guard(bodyBuilder);
    Block *foldBody = &reduceOp.getBody().emplaceBlock();
    BlockArgument idxArg = foldBody->addArgument(indexTy, loc);
    bodyBuilder.setInsertionPointToEnd(foldBody);
    Value loaded = MAP::LoadOp::create(
        bodyBuilder, loc, inputTy.getElementType(), inputArg, idxArg);
    MAP::YieldOp::create(bodyBuilder, loc, loaded);
  }

  for (auto [outputArg, field] : llvm::zip_equal(
           outputArgs, reduceOp.getResults().take_back(outputArgs.size())))
    MAP::StoreOp::create(bodyBuilder, loc, outputArg, rowArg, field);

  op->replaceAllUsesWith(rowwiseOp.getResults());
  op->erase();
  return success();
}

// Wraps a lowering's `LogicalResult` in `lowerMOOpToMAP`'s contract: the op
// was replaced in place, with no opaque op to return.
FailureOr<Operation *> toLowerResult(LogicalResult result) {
  if (failed(result))
    return failure();
  return nullptr;
}

// Returns `op`'s kernel adaptor, or emits an error: nothing after this pass
// lowers an MO kernel op.
FailureOr<MOGG::KernelDeclAdaptor>
getKernelAdaptor(Operation *op, MOGG::MojoRegistry &registry) {
  ErrorOr<MOGG::KernelDeclAdaptor> adaptor =
      MOGG::getMojoKernelAdaptor(registry, op);
  if (adaptor.isError()) {
    op->emitOpError("MOToMAP: ") << adaptor.getError();
    return failure();
  }
  return std::move(*adaptor);
}

// A view lowers to a `map.iter.elementwise` expressing its index map, which
// fuses with its neighbors. A backend that registered a whole-tensor kernel
// for it is called instead, like any other op's.
template <typename ViewOp>
FailureOr<Operation *> lowerView(ViewOp op, MOGG::MojoRegistry &registry,
                                 LogicalResult (*lowerToForeach)(ViewOp)) {
  ErrorOr<MOGG::KernelDeclAdaptor> adaptor =
      MOGG::getMojoKernelAdaptor(registry, op);
  if (adaptor.isError())
    return toLowerResult(lowerToForeach(op));
  return lowerToOpaque(op, *adaptor);
}

// `mo.mutable.store` lowers to a loop that stores into its buffer input,
// through its kernel's elementwise symbol.
FailureOr<Operation *> lowerMutableStore(MO::MutableStoreOp op,
                                         MOGG::MojoRegistry &registry) {
  FailureOr<MOGG::KernelDeclAdaptor> adaptor = getKernelAdaptor(op, registry);
  if (failed(adaptor))
    return failure();
  return toLowerResult(lowerMutableStoreToForeach(op, *adaptor));
}

// Every other op lowers through its kernel's kind: a reduction to a
// `map.iter.rowwise`, an elementwise kernel to a `map.iter.elementwise`, and
// anything else to a `map.iter.opaque`.
FailureOr<Operation *> lowerThroughKernel(Operation *op,
                                          MOGG::MojoRegistry &registry) {
  FailureOr<MOGG::KernelDeclAdaptor> adaptor = getKernelAdaptor(op, registry);
  if (failed(adaptor))
    return failure();
  if (adaptor->isReduction())
    return toLowerResult(lowerReductionToRowwise(op, *adaptor));
  if (adaptor->isElementwise())
    return toLowerResult(lowerElementwiseToForeach(op, *adaptor));
  return lowerToOpaque(op, *adaptor);
}

// See `lowerMOOpToMAP`.
FailureOr<Operation *> lowerOp(Operation *op, MOGG::MojoRegistry &registry) {
  return TypeSwitch<Operation *, FailureOr<Operation *>>(op)
      .Case([&](MO::SliceOp view) {
        return lowerView(view, registry, lowerSliceToForeach);
      })
      .Case([&](MO::Static::SliceOp view) {
        return lowerView(view, registry, lowerStaticSliceToForeach);
      })
      .Case([&](MO::TransposeOp view) {
        return lowerView(view, registry, lowerTransposeToForeach);
      })
      .Case([&](MO::Static::BroadcastToOp view) {
        return lowerView(view, registry, lowerBroadcastToForeach);
      })
      .Case([&](MO::Static::ReshapeOp view) {
        return lowerView(view, registry, lowerReshapeToForeach);
      })
      .Case([&](MO::ConcatOp view) {
        return lowerView(view, registry, lowerConcatToForeach);
      })
      .Case([&](MO::MutableStoreOp store) {
        return lowerMutableStore(store, registry);
      })
      .Default([&](Operation *) { return lowerThroughKernel(op, registry); });
}

struct MOToMAPPass : public M::MO::impl::MOToMAPBase<MOToMAPPass> {
  using Base::Base;

  void runOnOperation() override {
    MOGG::MojoRegistry registry(getOperation());

    SmallVector<Operation *> worklist;
    WalkResult walkResult = getOperation()->walk([&](Operation *op) {
      Dialect *dialect = op->getDialect();
      if (dialect && isa<MO::MODialect>(dialect) && !hasLowerableRank(op)) {
        op->emitError() << "'" << op->getName().getStringRef()
                        << "' op has a tensor whose rank exceeds the maximum "
                           "supported rank of "
                        << kMaxRank << "; the graph cannot be lowered";
        return WalkResult::interrupt();
      }
      if (shouldLower(op))
        worklist.push_back(op);
      return WalkResult::advance();
    });
    if (walkResult.wasInterrupted())
      return signalPassFailure();

    for (Operation *op : worklist)
      if (failed(lowerOp(op, registry)))
        return signalPassFailure();
  }
};

} // namespace

FailureOr<Operation *> lowerMOOpToMAP(Operation *op,
                                      MOGG::MojoRegistry &registry) {
  return lowerOp(op, registry);
}

} // namespace M::MO
