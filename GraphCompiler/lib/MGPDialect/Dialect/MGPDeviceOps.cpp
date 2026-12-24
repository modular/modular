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

#include "GraphCompiler/Interfaces/EmitMojoState.h"
#include "GraphCompiler/MGPDialect/Dialect/MGPOps.h"
#include "GraphCompiler/MGPDialect/Dialect/MGPTypes.h"
#include "GraphCompiler/MGPDialect/Dialect/MGPUtils.h"
#include "GraphCompiler/MOGGDialect/Analysis/MojoRegistry.h"
#include "GraphCompiler/MOGGDialect/MOGGOps.h"
#include "GraphCompiler/MOGGDialect/Support/MojoBuilder.h"
#include "GraphCompiler/Support/Diagnostic.h"
#include "Mojo/LITDialect/LITOps.h"
#include "Support/AssertStream.h"
#include "Support/Buffer.h"
#include "Support/Compiler/VerifyUtils.h"
#include "Support/ErrorOr.h"
#include "Support/MDialect/MAttrs.h"
#include "Support/MDialect/ParserUtils.h"
#include "Support/ML/SizeUtils.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/Support/Base64.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>

using namespace M;
using namespace MGP;

//===----------------------------------------------------------------------===//
// Utils
//===----------------------------------------------------------------------===//

/// Defaults an unset device to <"cpu", 0>.
static void getDeviceAttrOrDefault(MLIRContext *ctx, DeviceRefAttr &device) {
  if (!device)
    device = DeviceRefAttr::getDefault(ctx);
}

static uint64_t computeRawAlign(ElementsAttr value) {
  ErrorOr<std::optional<uint64_t>> errOrOptAlign = getImpliedAlignment(value);
  // The error is reported when the op is verified.
  if (errOrOptAlign.isError())
    return 0;

  return optSizeToRawSize(*errOrOptAlign);
}

static llvm::StringRef primitiveMojoName(MOGG::PrimitiveDeclOp decl) {
  // ImportPackages sets sym_name to the fully-qualified Mojo name.
  return decl.getSymNameAttr().strref();
}

// Returns one '0' or '1' digit per bit, starting from bit 0.
static std::string toDigits(const llvm::SmallBitVector &bits) {
  std::string digits;
  digits.reserve(bits.size());
  for (size_t i : llvm::seq(bits.size()))
    digits.push_back(bits.test(i) ? '1' : '0');
  return digits;
}

// Emits a typed Array[Int, N] declaration and returns the variable name.
template <typename T>
static MOGG::MojoValue inlineArray(MOGG::EmitMojoState &state,
                                   ArrayRef<T> values, bool isComptime = true,
                                   MOGG::MojoValue elementType = "Int") {
  auto mojoValues = llvm::map_to_vector(
      values, [](T value) { return MOGG::MojoValue(value); });

  std::string type;
  llvm::raw_string_ostream os(type);

  os << MOGG::kStructArray << "[" << elementType << ", " << values.size()
     << "]";

  auto mojoType = MOGG::MojoValue(std::move(type));

  if (isComptime)
    return state.file->comptime(state.file->listLiteral(mojoValues),
                                /*type=*/&mojoType);

  auto var = state.file->varDecl(mojoType);
  state.file->assign(var, state.file->listLiteral(mojoValues));
  return var;
}

//===----------------------------------------------------------------------===//
// RuntimeCreateOp
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// DeviceContextProfileStartOp
//===----------------------------------------------------------------------===//

LogicalResult DeviceContextProfileStartOp::verify() {
  return verifyConsistentDevices(getOperation(), {getBDevice()});
}

//===----------------------------------------------------------------------===//
// DeviceContextProfileEndOp
//===----------------------------------------------------------------------===//

LogicalResult DeviceContextProfileEndOp::verify() {
  return verifyConsistentDevices(getOperation(), {getBDevice()});
}

//===----------------------------------------------------------------------===//
// ModuleLoadOp
//===----------------------------------------------------------------------===//

LogicalResult ModuleLoadOp::verify() {
  return verifyConsistentDevices(getOperation(), {getEDevice()});
}

//===----------------------------------------------------------------------===//
// BufferConstantExternalOp
//===----------------------------------------------------------------------===//

LogicalResult BufferConstantExternalOp::verify() {
  uint64_t align = getBAlign();
  if (!isValidOptAlign(align))
    return emitOpError("invalid alignment ") << align << ".";

  return success();
}

LogicalResult BufferConstantExternalOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, Adaptor adaptor,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  DeviceRefAttr device = adaptor.getCDeviceAttr();
  getDeviceAttrOrDefault(context, device);
  inferredReturnTypes.emplace_back(DeviceBufferType::get(context, device));
  return success();
}

//===----------------------------------------------------------------------===//
// BufferConstantOp
//===----------------------------------------------------------------------===//

void BufferConstantOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                             ElementsAttr value) {
  return build(odsBuilder, odsState, value, computeRawAlign(value));
}

LogicalResult BufferConstantOp::verify() {
  ElementsAttr value = getValue();
  ShapedType shapedType = cast<ShapedType>(value.getType());
  if (value.size() != shapedType.getNumElements())
    return emitOpError("does not support splat attributes.");
  if (!shapedType.hasRank() || shapedType.getShape().size() != 1)
    return emitOpError("only supports rank-1 attributes.");
  Type elemType = value.getElementType();
  if (!elemType.isUnsignedInteger(8))
    return emitOpError("only supports attributes of uint8_t elements")
           << " (have " << elemType << ").";

  // Only BufferAttr and DenseResourceElementsAttr can convey an alignment.
  ErrorOr<std::optional<uint64_t>> errOrOptAlign = getImpliedAlignment(value);
  if (auto *error = errOrOptAlign.getError())
    return emitOpError(error);

  if (!isValidOptAlign(*errOrOptAlign))
    return emitOpError("invalid alignment ") << **errOrOptAlign << ".";

  if (getOptAlign().has_value() != errOrOptAlign->has_value()) {
    return emitOpError("expected alignment operand if and only if value "
                       "operand has alignment.");
  }
  if (getOptAlign().has_value() && *getOptAlign() != **errOrOptAlign) {
    return emitOpError(
               "expected operand alignment to match attribute's alignment (")
           << *getOptAlign() << " vs " << **errOrOptAlign << ").";
  }

  return success();
}

LogicalResult BufferConstantOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, Adaptor adaptor,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  DeviceRefAttr device = DeviceRefAttr::getDefault(context);
  inferredReturnTypes.emplace_back(DeviceBufferType::get(context, device));
  return success();
}

std::optional<uint64_t> BufferConstantOp::getOptAlign() {
  return rawSizeToOptSize(getRawAlign());
}

//===----------------------------------------------------------------------===//
// BufferAllocOp
//===----------------------------------------------------------------------===//
bool BufferAllocOp::isThrows(mlir::SymbolTable &) { return true; }

LogicalResult BufferAllocOp::emitMojo(MOGG::EmitMojoState &state) {
  using namespace MOGG;

  auto primDecl = state.registry.lookupPrimitive(getOperationName());
  MojoValue function(primitiveMojoName(primDecl));

  MojoValue byteSizeVar = state.getMojoValueFor(getRuntimeSize());
  MojoValue deviceCtxVar = state.getMojoValueFor(getDeviceContext());

  // Uncached: two allocations of one size are two buffers, not one value.
  MojoValue result =
      state.file->var(function({byteSizeVar, deviceCtxVar}), /*cache=*/false);
  state.setMojoValueFor(getResult(), result);

  return success();
}

LogicalResult BufferAllocOp::verify() {
  if (getDevice() != getOutBuffer().getType().getDevice()) {
    return emitOpError("expected result buffer device does not match actual "
                       "result buffer device (")
           << getDevice() << " vs " << getOutBuffer().getType().getDevice()
           << ").";
  }
  if (!isValidRawAlign(getRawAlign()))
    return emitOpError("invalid alignment ") << getRawAlign() << ".";
  return verifyConsistentDevices(getOperation(), {getDevice()});
}

LogicalResult BufferAllocOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, Adaptor adaptor,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  DeviceRefAttr device = adaptor.getDevice();
  getDeviceAttrOrDefault(context, device);
  inferredReturnTypes.emplace_back(DeviceBufferType::get(context, device));
  return success();
}

void BufferAllocOp::setInChain(Value chain) {
  getInChainMutable().assign(chain);
}

//===----------------------------------------------------------------------===//
// BufferHostToDeviceOp
//===----------------------------------------------------------------------===//
bool BufferHostToDeviceOp::isThrows(mlir::SymbolTable &) { return true; }

LogicalResult BufferHostToDeviceOp::emitMojo(MOGG::EmitMojoState &state) {
  using namespace MOGG;

  auto primDecl = state.registry.lookupPrimitive(getOperationName());
  MojoValue function(primitiveMojoName(primDecl));

  MojoValue hostDeviceParam =
      MojoValue(getHostDevice() ? getHostDevice().getLabel() : "cpu").quote();
  MojoValue otherDeviceParam =
      MojoValue(getOtherDevice() ? getOtherDevice().getLabel() : "gpu").quote();

  state.file->call(function, {hostDeviceParam, otherDeviceParam},
                   state.getMojoValuesFor(getOperands().drop_front()));

  return success();
}

LogicalResult BufferHostToDeviceOp::verify() {
  if (getHostBuffer().getType().getDevice() != getHostDevice())
    return emitOpError("expected host buffer to be on 'host' device ")
           << getHostDevice() << ".";
  if (getOtherBuffer().getType().getDevice() != getOtherDevice())
    return emitOpError("expected other buffer to be on 'other' device ")
           << getOtherDevice() << ".";
  return success();
}

InOutSignatureAttr::InOutSemantics
BufferHostToDeviceOp::getInOutSemantics(size_t index) {
  assert(index < getNumOperands());
  return index == getOtherBufferMutable().getOperandNumber()
             ? InOutSignatureAttr::kOut
             : InOutSignatureAttr::kIn;
}

//===----------------------------------------------------------------------===//
// BufferMemsetOp
//===----------------------------------------------------------------------===//
bool BufferMemsetOp::isThrows(mlir::SymbolTable &) { return true; }

LogicalResult BufferMemsetOp::emitMojo(MOGG::EmitMojoState &state) {
  using namespace MOGG;

  auto primDecl = state.registry.lookupPrimitive(getOperationName());
  MojoValue function(primitiveMojoName(primDecl));

  MojoValue deviceParam =
      MojoValue(getBuffer().getType().getDevice().getLabel()).quote();
  MojoValue bufferVal = state.getMojoValueFor(getBuffer());
  MojoValue valueBitsVal = getValueBits();
  MojoValue elemSizeVal = getElemSize();
  MojoValue deviceCtxVal = state.getMojoValueFor(getDeviceContext());

  state.file->call(function, {deviceParam},
                   {bufferVal, valueBitsVal, elemSizeVal, deviceCtxVal});

  return success();
}

LogicalResult BufferMemsetOp::verify() {
  uint64_t elemSize = getElemSize();
  if (elemSize != 1 && elemSize != 2 && elemSize != 4 && elemSize != 8)
    return emitOpError("elemSize must be one of 1, 2, 4, or 8 bytes, got ")
           << elemSize << ".";
  return verifyConsistentDevices(getOperation(), {getDevice()});
}

InOutSignatureAttr::InOutSemantics
BufferMemsetOp::getInOutSemantics(size_t index) {
  assert(index < getNumOperands());
  return index == getBufferMutable().getOperandNumber()
             ? InOutSignatureAttr::kOut
             : InOutSignatureAttr::kIn;
}

//===----------------------------------------------------------------------===//
// BufferDeviceToHostOp
//===----------------------------------------------------------------------===//

bool BufferDeviceToHostOp::isThrows(mlir::SymbolTable &) { return true; }

LogicalResult BufferDeviceToHostOp::emitMojo(MOGG::EmitMojoState &state) {
  using namespace MOGG;

  auto primDecl = state.registry.lookupPrimitive(getOperationName());
  MojoValue function(primitiveMojoName(primDecl));

  MojoValue otherDeviceParam =
      MojoValue(getOtherDevice() ? getOtherDevice().getLabel() : "gpu").quote();
  MojoValue hostDeviceParam =
      MojoValue(getHostDevice() ? getHostDevice().getLabel() : "cpu").quote();

  state.file->call(function, {otherDeviceParam, hostDeviceParam},
                   state.getMojoValuesFor(getOperands().drop_front()));

  return success();
}

LogicalResult BufferDeviceToHostOp::verify() {
  if (getHostBuffer().getType().getDevice() != getHostDevice())
    return emitOpError("expected host buffer to be on 'host' device ")
           << getHostDevice() << ".";
  if (getOtherBuffer().getType().getDevice() != getOtherDevice())
    return emitOpError("expected other buffer to be on 'other' device ")
           << getOtherDevice() << ".";
  return success();
}

InOutSignatureAttr::InOutSemantics
BufferDeviceToHostOp::getInOutSemantics(size_t index) {
  assert(index < getNumOperands());
  return index == getHostBufferMutable().getOperandNumber()
             ? InOutSignatureAttr::kOut
             : InOutSignatureAttr::kIn;
}

//===----------------------------------------------------------------------===//
// BufferDeviceToDeviceOp
//===----------------------------------------------------------------------===//

bool BufferDeviceToDeviceOp::isThrows(mlir::SymbolTable &) { return true; }

LogicalResult BufferDeviceToDeviceOp::emitMojo(MOGG::EmitMojoState &state) {
  using namespace MOGG;

  auto primDecl = state.registry.lookupPrimitive(getOperationName());
  MojoValue function(primitiveMojoName(primDecl));

  MojoValue srcDeviceParam = MojoValue(getSrcDevice().getLabel()).quote();
  MojoValue destDeviceParam = MojoValue(getDstDevice().getLabel()).quote();

  state.file->call(function, {srcDeviceParam, destDeviceParam},
                   state.getMojoValuesFor(getOperands().drop_front()));

  return success();
}

LogicalResult BufferDeviceToDeviceOp::verify() {
  if (getSrcDevice().getLabel() != getDstDevice().getLabel()) {
    return emitOpError("expecting source and destination devices to have the "
                       "same device label.");
  }
  if (getSrcBuffer().getType().getDevice() != getSrcDevice() ||
      getDstBuffer().getType().getDevice() != getDstDevice()) {
    return emitOpError(
               "expecting input chain and source buffer to be on device '")
           << getSrcDevice()
           << "', and output chain and destination buffer to be on device '"
           << getDstDevice() << "'.";
  }
  return success();
}

InOutSignatureAttr::InOutSemantics
BufferDeviceToDeviceOp::getInOutSemantics(size_t index) {
  assert(index < getNumOperands());
  return index == getDstBufferMutable().getOperandNumber()
             ? InOutSignatureAttr::kOut
             : InOutSignatureAttr::kIn;
}

//===----------------------------------------------------------------------===//
// BufferConcatOp
//===----------------------------------------------------------------------===//

LogicalResult BufferConcatOp::verify() {
  if (getOutBuffer().getType().getDevice() != getBDevice()) {
    return emitOpError("expected output buffer device does not match actual "
                       "output buffer device (")
           << getBDevice() << " vs " << getOutBuffer().getType().getDevice()
           << ").";
  }
  return verifyConsistentDevices(getOperation(), {getBDevice()});
}

InOutSignatureAttr::InOutSemantics
BufferConcatOp::getInOutSemantics(size_t index) {
  assert(index < getNumOperands());
  return index == getOutBufferMutable().getOperandNumber()
             ? InOutSignatureAttr::kOut
             : InOutSignatureAttr::kIn;
}

bool BufferConcatOp::isThrows(mlir::SymbolTable &) { return true; }

LogicalResult BufferConcatOp::emitMojo(MOGG::EmitMojoState &state) {
  using namespace MOGG;

  auto primDecl = state.registry.lookupPrimitive(getOperationName());
  MojoValue function(primitiveMojoName(primDecl));

  MojoValue bDevice = getBDevice().getLabel();
  MojoValue output = state.getMojoValueFor(getOutBuffer());
  MojoValue ctx = state.getMojoValueFor(getCtx());

  auto inputValues =
      llvm::map_to_vector(getInBuffers(), [&](Value val) -> MojoValue {
        return state.getMojoValueFor(val);
      });

  MojoValue inputBuffers =
      inlineArray<MojoValue>(state, inputValues, /*isComptime=*/false,
                             /*elementType=*/kStructOwnedByteBuffer);
  state.file->call(function, bDevice.quote(), {output, inputBuffers, ctx});

  return success();
}

//===----------------------------------------------------------------------===//
// BufferSliceOp
//===----------------------------------------------------------------------===//
bool BufferSliceOp::isThrows(mlir::SymbolTable &) { return true; }

LogicalResult BufferSliceOp::emitMojo(MOGG::EmitMojoState &state) {
  using namespace MOGG;

  auto primDecl = state.registry.lookupPrimitive(getOperationName());
  MojoValue function(primitiveMojoName(primDecl));

  MojoValue res =
      state.file->var(function(state.getMojoValuesFor(getOperands())));
  state.setMojoValueFor(getOutBuffer(), res);

  return success();
}

LogicalResult BufferSliceOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, Adaptor adaptor,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  auto inBufferTy = dyn_cast<DeviceBufferType>(adaptor.getInBuffer().getType());
  if (!inBufferTy)
    return failure();
  inferredReturnTypes.emplace_back(
      DeviceBufferType::get(context, inBufferTy.getDevice()));
  return success();
}

LogicalResult BufferSliceOp::verify() {
  if (getDeviceContext().getType().getDevice() !=
      getInBuffer().getType().getDevice())
    return emitOpError(
        "device context must be on the same device as the input buffer");
  return success();
}

bool BufferSliceOp::extendsLifetime(size_t operandIndex, size_t resultIndex) {
  return operandIndex == getInBufferMutable().getOperandNumber();
}

bool BufferSliceOp::mayAlias(size_t operandIndex, size_t resultIndex) {
  return operandIndex == getInBufferMutable().getOperandNumber();
}

//===----------------------------------------------------------------------===//
// BufferBulkSliceOp
//===----------------------------------------------------------------------===//

LogicalResult BufferBulkSliceOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, Adaptor adaptor,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  auto baseType = dyn_cast<DeviceBufferType>(adaptor.getBaseBuffer().getType());
  if (!baseType)
    return failure();

  auto resultType = DeviceBufferType::get(context, baseType.getDevice());
  inferredReturnTypes.append(adaptor.getOffsets().size(), resultType);
  return success();
}

LogicalResult BufferBulkSliceOp::verify() {
  if (!llvm::all_equal(
          {getOffsets().size(), getSizes().size(), getOutBuffers().size()}))
    return emitOpError("offsets, sizes, and results must have the same count");
  if (getDeviceContext().getType().getDevice() !=
      getBaseBuffer().getType().getDevice())
    return emitOpError(
        "device context must be on the same device as the base buffer");
  return success();
}

bool BufferBulkSliceOp::extendsLifetime(size_t operandIndex,
                                        size_t /*resultIndex*/) {
  return operandIndex == getBaseBufferMutable().getOperandNumber();
}

bool BufferBulkSliceOp::mayAlias(size_t operandIndex, size_t /*resultIndex*/) {
  return operandIndex == getBaseBufferMutable().getOperandNumber();
}

bool BufferBulkSliceOp::isThrows(mlir::SymbolTable &) { return true; }

LogicalResult BufferBulkSliceOp::emitMojo(MOGG::EmitMojoState &state) {
  using namespace MOGG;

  auto primDecl = state.registry.lookupPrimitive(getOperationName());
  MojoValue function(primitiveMojoName(primDecl));

  auto offsets = llvm::map_to_vector(
      getOffsets(), [&](Value v) { return state.getMojoValueFor(v); });

  auto sizes = llvm::map_to_vector(
      getSizes(), [&](Value v) { return state.getMojoValueFor(v); });

  MojoValue offsetsArray =
      inlineArray(state, ArrayRef(offsets), /*isComptime=*/false);
  MojoValue sizesArray =
      inlineArray(state, ArrayRef(sizes), /*isComptime=*/false);
  MojoValue baseArg = state.getMojoValueFor(getBaseBuffer());
  MojoValue deviceCtxVar = state.getMojoValueFor(getDeviceContext());

  // Returns Array[OwnedByteBuffer, N].
  MojoValue result = state.file->var(
      function({baseArg, offsetsArray, sizesArray, deviceCtxVar}));

  // Bind each slice to a named var: consumers may transfer it with `^`, which
  // needs an origin a subscript expression lacks.
  for (auto &&[i, outBuf] : llvm::enumerate(getOutBuffers()))
    state.setMojoValueFor(outBuf, state.file->var(result[i]));

  return success();
}

//===----------------------------------------------------------------------===//
// BufferToIndexOp
//===----------------------------------------------------------------------===//
bool BufferToIndexOp::isThrows(mlir::SymbolTable &) { return true; }

LogicalResult BufferToIndexOp::emitMojo(MOGG::EmitMojoState &state) {
  using namespace MOGG;

  auto primDecl = state.registry.lookupPrimitive(getOperationName());
  MojoValue function(primitiveMojoName(primDecl));

  MojoValue bufferVar = state.getMojoValueFor(getInBuffer());

  MojoValue result = state.file->var(function({bufferVar}));

  state.setMojoValueFor(getOut(), result);

  return success();
}

//===----------------------------------------------------------------------===//
// BufferToBoolOp
//===----------------------------------------------------------------------===//
LogicalResult BufferToBoolOp::emitMojo(MOGG::EmitMojoState &state) {
  using namespace MOGG;
  auto primDecl = state.registry.lookupPrimitive(getOperationName());
  MojoValue function(primitiveMojoName(primDecl));

  DeviceBufferType bufferType = getBuffer().getType();
  MojoValue deviceParam = MojoValue(bufferType.getDevice().getLabel()).quote();

  state.setMojoValueFor(getResult(),
                        state.file->var(function[{deviceParam}](
                            {state.getMojoValueFor(getBuffer())})));
  return success();
}

LogicalResult BufferToBoolOp::verify() {
  return verifyConsistentDevices(getOperation(), {getDevice()});
}

//===----------------------------------------------------------------------===//
// BufferSetWithIndexOp
//===----------------------------------------------------------------------===//
bool BufferSetWithIndexOp::isThrows(mlir::SymbolTable &) { return true; }

LogicalResult BufferSetWithIndexOp::emitMojo(MOGG::EmitMojoState &state) {
  using namespace MOGG;

  auto primDecl = state.registry.lookupPrimitive(getOperationName());
  MojoValue function(primitiveMojoName(primDecl));

  DeviceBufferType bufferType = getBuffer().getType();
  MojoValue deviceParam = MojoValue(bufferType.getDevice().getLabel()).quote();

  SmallVector<MojoValue> args;
  args.reserve(getNumOperands());
  args.emplace_back(state.getMojoValueFor(getBuffer()));
  args.append(state.getMojoValuesFor(getValues()));

  state.file->call(function, {deviceParam}, args);

  return success();
}

LogicalResult BufferSetWithIndexOp::verify() {
  return verifyConsistentDevices(getOperation(), {getDevice()});
}

InOutSignatureAttr::InOutSemantics
BufferSetWithIndexOp::getInOutSemantics(size_t index) {
  assert(index < getNumOperands());
  return index == getBufferMutable().getOperandNumber()
             ? InOutSignatureAttr::kOut
             : InOutSignatureAttr::kIn;
}

//===----------------------------------------------------------------------===//
// BufferPlanOp
//===----------------------------------------------------------------------===//

LogicalResult BufferPlanOp::emitMojo(MOGG::EmitMojoState &state) {
  using namespace MOGG;

  auto primDecl = state.registry.lookupPrimitive(getOperationName());
  MojoValue function(primitiveMojoName(primDecl));

  MojoValue alignmentsParam = inlineArray(state, getAlignments());

  // One string literal of 0/1 digits instead of a list literal: the Mojo
  // parser resolves an overload and implicit conversion per element, and
  // elaboration unrolls the Array constructor once per element (GEX-4663).
  MojoValue canShareParam = MojoValue(toDigits(getCanShare())).quote();

  auto sizeArgs = llvm::map_to_vector(
      getSizes(), [&](Value size) { return state.getMojoValueFor(size); });
  MojoValue sizesArray = state.file->arrayVar("Int", sizeArgs);

  MojoValue staticOffsetsParam = inlineArray(state, getStaticOffsets());
  MojoValue staticSizeParam(static_cast<int64_t>(getStaticSize()));

  // [alignments, canShare, staticOffsets, staticSize](sizes)
  //   -> (highWatermark, offsets: Array)
  MojoValue result = state.file->var(
      function[{alignmentsParam, canShareParam, staticOffsetsParam,
                staticSizeParam}]({sizesArray}));

  state.setMojoValueFor(getHighWatermark(), result[0]);

  for (auto &&[i, offset] : llvm::enumerate(getOffsets()))
    state.setMojoValueFor(offset, result[1][i]);

  return success();
}

namespace {

// Plans the allocations with constant sizes and moves them into the op's
// static offsets, placed after any allocations already planned there.
struct PlanConstantAllocations final : public OpRewritePattern<BufferPlanOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(BufferPlanOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<size_t> constantIndices;
    SmallVector<size_t> dynamicIndices;
    SmallVector<int64_t> constantSizes;
    for (auto [i, size] : llvm::enumerate(op.getSizes())) {
      IntegerAttr constantAttr;
      if (matchPattern(size, m_Constant(&constantAttr))) {
        constantIndices.push_back(i);
        constantSizes.push_back(constantAttr.getInt());
      } else {
        dynamicIndices.push_back(i);
      }
    }

    if (constantIndices.empty())
      return failure();

    size_t n = op.getSizes().size();
    const llvm::SmallBitVector &canShare = op.getCanShare();
    ArrayRef<int64_t> alignments = op.getAlignments();
    auto subMatrix = [&](ArrayRef<size_t> indices) {
      size_t m = indices.size();
      llvm::SmallBitVector result(m * m);
      for (auto [a, i] : llvm::enumerate(indices))
        for (auto [b, j] : llvm::enumerate(indices))
          if (canShare.test(i * n + j))
            result.set(a * m + b);
      return result;
    };
    auto subAlignments = [&](ArrayRef<size_t> indices) {
      return llvm::map_to_vector(indices,
                                 [&](size_t i) { return alignments[i]; });
    };

    SmallVector<int64_t> constantAlignments = subAlignments(constantIndices);
    BufferPlan plan = planBuffers(constantSizes, constantAlignments,
                                  subMatrix(constantIndices));

    int64_t constantAlignment = llvm::accumulate(
        constantAlignments, int64_t{1}, [](int64_t acc, int64_t alignment) {
          return std::max(acc, alignment);
        });

    SmallVector<int64_t> staticOffsets = llvm::to_vector(op.getStaticOffsets());
    size_t numOldStatic = staticOffsets.size();
    auto start = static_cast<int64_t>(
        llvm::alignTo(op.getStaticSize(), constantAlignment));
    for (int64_t offset : plan.offsets)
      staticOffsets.push_back(start + offset);

    auto dynamicSizes = llvm::map_to_vector(
        dynamicIndices, [&](size_t i) { return op.getSizes()[i]; });
    auto newOp = BufferPlanOp::create(
        rewriter, op.getLoc(), dynamicSizes, subAlignments(dynamicIndices),
        subMatrix(dynamicIndices), staticOffsets, start + plan.highWatermark);

    ValueRange newOffsets = newOp.getOffsets();
    SmallVector<Value> results;
    results.push_back(newOp.getHighWatermark());
    results.append(newOffsets.begin(), newOffsets.begin() + numOldStatic);
    results.resize(1 + numOldStatic + n);
    for (auto [k, i] : llvm::enumerate(constantIndices))
      results[1 + numOldStatic + i] = newOffsets[numOldStatic + k];
    size_t numStatic = staticOffsets.size();
    for (auto [k, i] : llvm::enumerate(dynamicIndices))
      results[1 + numOldStatic + i] = newOffsets[numStatic + k];

    rewriter.replaceOp(op, results);
    return success();
  }
};

} // namespace

void BufferPlanOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                               MLIRContext *ctx) {
  patterns.add<PlanConstantAllocations>(ctx);
}

LogicalResult BufferPlanOp::verify() {
  size_t totalAllocs = getSizes().size();
  ArrayRef<int64_t> staticOffsets = getStaticOffsets();
  size_t numStatic = staticOffsets.size();

  auto staticSize = static_cast<int64_t>(getStaticSize());
  for (auto [i, offset] : llvm::enumerate(staticOffsets)) {
    if (offset < 0 || offset > staticSize)
      return emitOpError("expected static offset ")
             << i << " (" << offset
             << ") to be in [0, staticSize = " << staticSize << "]";
  }

  if (getOffsets().size() != numStatic + totalAllocs) {
    return emitOpError("expected number of offsets (")
           << getOffsets().size() << ") to equal staticOffsets size ("
           << numStatic << ") + number of sizes (" << totalAllocs
           << ") = " << numStatic + totalAllocs;
  }

  if (getAlignments().size() != totalAllocs) {
    return emitOpError("expected alignments to have size equal to total number "
                       "of allocations (")
           << totalAllocs << ")";
  }

  if (llvm::any_of(getAlignments(),
                   [](int64_t alignment) { return alignment < 0; }))
    return emitOpError("expected alignments to be non-negative");

  if (getCanShare().size() != totalAllocs * totalAllocs) {
    return emitOpError("expected canShare to have size N*N = ")
           << totalAllocs * totalAllocs << " for N=" << totalAllocs
           << " allocations, but got " << getCanShare().size();
  }

  const llvm::SmallBitVector &mat = getCanShare();
  for (size_t i : llvm::seq(totalAllocs)) {
    if (mat.test(i * totalAllocs + i))
      return emitOpError(
                 "expected canShare diagonal to be zero (allocation cannot "
                 "share with itself) at index ")
             << i;
    for (size_t j : llvm::seq(totalAllocs)) {
      bool ij = mat.test(i * totalAllocs + j);
      bool ji = mat.test(j * totalAllocs + i);
      if (ij != ji)
        return emitOpError("expected canShare to be symmetric: canShare[")
               << i << "][" << j << "]=" << ij << " != canShare[" << j << "]["
               << i << "]=" << ji;
    }
  }

  return success();
}

LogicalResult BufferPlanOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, Adaptor adaptor,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  size_t numStatic = adaptor.getStaticOffsets().size();

  // 1 high watermark + static offsets + one offset per size.
  inferredReturnTypes.clear();
  inferredReturnTypes.resize(1 + numStatic + adaptor.getSizes().size(),
                             IndexType::get(context));

  return success();
}

//===----------------------------------------------------------------------===//
// TensorCreateOp
//===----------------------------------------------------------------------===//

LogicalResult TensorCreateOp::verify() {
  auto expectedOutTensorType = DeviceTensorType::get(
      getContext(), getBuffer().getType().getDevice(),
      getTensorSpec().getType(), static_cast<bool>(getMut()),
      static_cast<bool>(getStable()), /*shapeOnly=*/false);
  if (expectedOutTensorType != getOutTensor().getType()) {
    return emitOpError("expected output tensor type does not match "
                       "actual output tensor type (")
           << expectedOutTensorType << " vs " << getOutTensor().getType()
           << ").";
  }
  return success();
}

LogicalResult TensorCreateOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, Adaptor adaptor,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  auto tensorSpecType =
      dyn_cast<TensorSpecType>(adaptor.getTensorSpec().getType());
  if (!tensorSpecType) {
    return mlir::emitError(location.value_or(adaptor.getInChain().getLoc()),
                           "expected tensor spec operand.");
  }

  DeviceRefAttr device =
      cast<DeviceBufferType>(adaptor.getBuffer().getType()).getDevice();
  inferredReturnTypes.emplace_back(DeviceTensorType::get(
      context, device, tensorSpecType, static_cast<bool>(adaptor.getMut()),
      static_cast<bool>(adaptor.getStable()), /*shapeOnly=*/false));
  return success();
}

bool TensorCreateOp::mayAlias(size_t operandIndex, size_t resultIndex) {
  return operandIndex == getBufferMutable().getOperandNumber();
}

//===----------------------------------------------------------------------===//
// DebugTensorPrintOp
//===----------------------------------------------------------------------===//
bool DebugTensorPrintOp::isThrows(mlir::SymbolTable &) { return true; }

LogicalResult DebugTensorPrintOp::emitMojo(MOGG::EmitMojoState &state) {
  auto primDecl = state.registry.lookupPrimitive(getOperationName());
  MOGG::MojoValue function(primitiveMojoName(primDecl));

  auto tensorSpec = getSpec().getType();
  MOGG::MojoValue specRankParam = int(tensorSpec.getRank());
  MOGG::MojoValue dtypeParam =
      state.mlirDTypeToMojoType(tensorSpec.getOptDType().value());

  MOGG::MojoValue tensorSpecAsyncVar = state.getMojoValueFor(getSpec());
  MOGG::MojoValue bufferVar = state.getMojoValueFor(getBuffer());
  MOGG::MojoValue labelLiteral = MOGG::MojoValue(getLabel()).quote();
  MOGG::MojoValue labelString =
      state.file->var(MOGG::kStructString({labelLiteral}));
  MOGG::MojoStringRef label(labelString);
  MOGG::MojoValue labelPtrVar = label.unsafePtr();
  MOGG::MojoValue labelSizeVar = label.byteLength();

  state.file->call(function, {specRankParam, dtypeParam},
                   {bufferVar, tensorSpecAsyncVar, labelPtrVar, labelSizeVar});

  return success();
}

//===----------------------------------------------------------------------===//
// DeviceEnablePeerAccessOp
//===----------------------------------------------------------------------===//

LogicalResult DeviceEnablePeerAccessOp::emitMojo(MOGG::EmitMojoState &state) {
  auto primDecl = state.registry.lookupPrimitive(getOperationName());
  MOGG::MojoValue function(primitiveMojoName(primDecl));
  state.file->call(function);
  return success();
}

//===----------------------------------------------------------------------===//
// SyncOp
//===----------------------------------------------------------------------===//

bool SyncOp::isThrows(mlir::SymbolTable &) { return true; }

LogicalResult SyncOp::emitMojo(MOGG::EmitMojoState &state) {
  using namespace MOGG;

  auto primDecl = state.registry.lookupPrimitive(getOperationName());
  MojoValue function(primitiveMojoName(primDecl));

  state.file->call(function, {},
                   state.getMojoValuesFor(getOperands().drop_front()));

  return success();
}

//===----------------------------------------------------------------------===//
// DeviceWaitOp
//===----------------------------------------------------------------------===//

bool DeviceWaitOp::isThrows(mlir::SymbolTable &) { return true; }

LogicalResult DeviceWaitOp::emitMojo(MOGG::EmitMojoState &state) {
  using namespace MOGG;

  auto primDecl = state.registry.lookupPrimitive(getOperationName());
  MojoValue function(primitiveMojoName(primDecl));

  // Everything but the in-chain.
  state.file->call(function, {},
                   state.getMojoValuesFor(getOperands().drop_front()));

  return success();
}
