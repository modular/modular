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

#include "Mojo/Interpreter/InterpreterState.h"
#include "Mojo/Interpreter/ParametricInterpreterState.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/Support/CompilerProfiling.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/DebugStringHelper.h"

#include <cstring>

using namespace M;
using namespace KGEN;

namespace {
constexpr llvm::StringLiteral kStructElemTypesError =
    "struct element types not resolved";
constexpr llvm::StringLiteral kStructElemLayoutError =
    "failed to get size/alignment for struct element type";
constexpr llvm::StringLiteral kStructIndexError =
    "struct field index out of bounds";

/// Returns the byte offset of the element a `kgen.struct.gep` chain reaches
/// from a pointer to `containerElementType`. Each level takes the struct's own
/// `getElementOffsets`, so a field whose size and alignment disagree, such as
/// an untagged union, is at the same offset here as in memory.
ErrorOr<int64_t> structGEPOffset(Type containerElementType,
                                 ArrayRef<int64_t> indices,
                                 TargetInfoAttr target) {
  int64_t offset = 0;
  Type current = containerElementType;
  for (int64_t index : indices) {
    auto structType = dyn_cast<StructType>(current);
    if (!structType) {
      // Might be a transparent wrapper which got flattened during lower-lit :(
      if (index != 0)
        return Error(kStructIndexError);
      continue;
    }

    std::optional<SmallVector<Type>> elementTypes =
        structType.getElementTypes();
    if (!elementTypes)
      return Error(kStructElemTypesError);
    std::optional<SmallVector<int64_t>> offsets =
        structType.getElementOffsets(target);
    if (!offsets)
      return Error(kStructElemLayoutError);

    if (index < 0 || static_cast<size_t>(index) >= offsets->size())
      return Error(kStructIndexError);

    offset += (*offsets)[index];
    current = (*elementTypes)[index];
  }
  return offset;
}
} // namespace

//===----------------------------------------------------------------------===//
// ParamApplyOp
//===----------------------------------------------------------------------===//

ErrorTreeOrSuccess ParamApplyOp::interpret(ArrayRef<Attribute> operands,
                                           InterpreterState &state) {
  llvm_unreachable("kgen.param.apply interpret undefined");
}

ErrorTreeOrSuccess
ParamApplyOp::parametric_interpret(ArrayRef<Attribute> operands,
                                   ParametricInterpreterState &state) {
  auto ops = state.getReboundAttribute(getOperandsAttr());
  auto callee =
      FuncSymbolGenerator::dynCast(state.getReboundAttribute(getCalleeAttr()));
  if (!callee || !callee.isFullyBound())
    return ErrorTree(getLoc(), "cannot find callee");

  auto operandsAttr = cast<ParameterExprArrayAttr>(ops);
  SmallVector<Attribute> arguments(operandsAttr.size());
  for (auto [idx, attr] : llvm::enumerate(operandsAttr.getValue()))
    arguments[idx] = attr;

  ErrorTreeOr<TypedAttr> result = state.interpretGenerator(
      callee, callee.getParamValues(), arguments, getLoc());

  if (result.isError())
    return result.takeError();

  state.appendParamValues({result.getValue()}, 0, this->getOperation());
  bool overwrite =
      state.overwriteDeclBinding(getParamDecl(), result.getValue());
  if (overwrite)
    state.clearParameterCache();

  return success();
}

template <typename Payload>
static ErrorOrSuccess populateContainsPtrPayload(Attribute value,
                                                 Payload &payload) {
  mlir::AttrTypeWalker walker;
  walker.addWalk(
      [](MemRefAttr memref) -> WalkResult { return WalkResult::interrupt(); });
  payload.value = value;
  payload.containsPtr = walker.walk(value).wasInterrupted();
  return success();
}

template <typename Payload>
ErrorTreeOrSuccess interpretIfContainsPtr(const Payload &payload,
                                          InterpreterState &state,
                                          Location loc) {
  if (!payload.containsPtr)
    return state.mapResults(payload.value);
  SmallVector<Attribute> attributes;
  attributes.push_back(payload.value);
  if (ErrorOrSuccess err = state.internalizeMemory(attributes); err.isError())
    return ErrorTree(loc, err.takeError());
  return state.mapResults(attributes.front());
}

template <typename Payload>
ErrorTreeOrSuccess parametricInterpretIfContainsPtr(
    const Payload &payload, ParametricInterpreterState &state, Location loc) {
  Attribute attr = state.getReboundAttribute(payload.value);
  if (!payload.containsPtr)
    return state.mapResults(attr);
  SmallVector<Attribute> attributes;
  attributes.push_back(payload.value);
  if (ErrorOrSuccess err = state.internalizeMemory(attributes); err.isError())
    return ErrorTree(loc, err.takeError());
  return state.mapResults(attributes.front());
}

//===----------------------------------------------------------------------===//
// ParamConstantOp
//===----------------------------------------------------------------------===//

OpFoldResult ParamConstantOp::fold(FoldAdaptor adaptor) {
  return getValueAttr();
}

ErrorOrSuccess ParamConstantOp::compile(Payload &payload,
                                        TargetInfoAttr target) {
  return populateContainsPtrPayload(getValue(), payload);
}

ErrorOrSuccess
ParamConstantOp::parametric_compile(Payload &payload, TargetInfoAttr target,
                                    ArrayRef<Attribute> operands,
                                    ParametricInterpreterState &state) {
  return populateContainsPtrPayload(state.getReboundAttribute(getValue()),
                                    payload);
}

ErrorTreeOrSuccess ParamConstantOp::interpret(ArrayRef<Attribute> operands,
                                              const Payload &payload,
                                              InterpreterState &state) {
  return interpretIfContainsPtr(payload, state, getLoc());
}

ErrorTreeOrSuccess
ParamConstantOp::parametric_interpret(ArrayRef<Attribute> operands,
                                      const Payload &payload,
                                      ParametricInterpreterState &state) {
  return parametricInterpretIfContainsPtr(payload, state, getLoc());
}

//===----------------------------------------------------------------------===//
// ParamDeclareOp
//===----------------------------------------------------------------------===//

ErrorTreeOrSuccess ParamDeclareOp::interpret(ArrayRef<Attribute> operands,
                                             InterpreterState &state) {
  llvm_unreachable("kgen.param.declare interpret undefined");
}

ErrorTreeOrSuccess
ParamDeclareOp::parametric_interpret(ArrayRef<Attribute> operands,
                                     ParametricInterpreterState &state) {
  TypedAttr value = state.getReboundAttribute(getValue());
  if (!value)
    return ErrorTree(getLoc(), "cannot interpret kgen.param.declare");

  state.appendParamValues({value}, 1, this->getOperation());
  state.overwriteDeclBinding(getParamDecl(), value);
  return success();
}

//===----------------------------------------------------------------------===//
// ParamMaterializeOp
//===----------------------------------------------------------------------===//

LogicalResult ParamMaterializeOp::canonicalize(ParamMaterializeOp op,
                                               PatternRewriter &rewriter) {
  // Decay to a constant if the parameter value is a constant value with no
  // memory references.
  if (!ParameterAttr::isSimpleConstant(op.getValue()))
    return rewriter.notifyMatchFailure(op, "value is not a simple constant");

  mlir::AttrTypeWalker walker;
  walker.addWalk([&](MemRefAttr ref) {
    for (MemoryBlobAttr blob : ref.getModel().getMemory())
      if (blob.getKind() != MemoryKind::ConstGlobal)
        return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (walker.walk(op.getValue()).wasInterrupted())
    return rewriter.notifyMatchFailure(op, "value has memory references");

  rewriter.replaceOpWithNewOp<ParamConstantOp>(op, op.getValue());
  return success();
}

ErrorOrSuccess ParamMaterializeOp::compile(Payload &payload,
                                           TargetInfoAttr target) {
  return populateContainsPtrPayload(getValue(), payload);
}

ErrorOrSuccess
ParamMaterializeOp::parametric_compile(Payload &payload, TargetInfoAttr target,
                                       ArrayRef<Attribute> operands,
                                       ParametricInterpreterState &state) {
  auto value = state.getReboundAttribute(getValue());
  return populateContainsPtrPayload(value, payload);
}

ErrorTreeOrSuccess ParamMaterializeOp::interpret(ArrayRef<Attribute> operands,
                                                 const Payload &payload,
                                                 InterpreterState &state) {
  return interpretIfContainsPtr(payload, state, getLoc());
}

ErrorTreeOrSuccess
ParamMaterializeOp::parametric_interpret(ArrayRef<Attribute> operands,
                                         const Payload &payload,
                                         ParametricInterpreterState &state) {

  return parametricInterpretIfContainsPtr(payload, state, getLoc());
}

//===----------------------------------------------------------------------===//
// RebindOp
//===----------------------------------------------------------------------===//
/// Fold away the rebind if the input and output types are the same.
OpFoldResult RebindOp::fold(FoldAdaptor adaptor) {
  if (getInput().getType() == getType()) {
    if (Attribute input = adaptor.getInput())
      return input;
    return getInput();
  }

  // If the input is a rebindop(x) from some other type then change this op to
  // rebind "x" instead of the result of rebind "x".  Even if the types differ,
  // they will all need to elaborate to the same type, so we might as well
  // simplify ourselves.
  bool foldedRebind = false;
  while (auto srcRebind = getInput().getDefiningOp<RebindOp>()) {
    setOperand(srcRebind.getInput());
    foldedRebind = true;
  }
  if (foldedRebind)
    return getResult();

  return {};
}

ErrorTreeOrSuccess RebindOp::interpret(ArrayRef<Attribute> operands,
                                       InterpreterState &state) {
  return state.interpretOpWithFolder(this->getOperation(), operands);
}

ErrorTreeOrSuccess
RebindOp::parametric_interpret(ArrayRef<Attribute> operands,
                               ParametricInterpreterState &state) {
  Type type = state.getReboundType(getType());
  if (TypedAttr attr = llvm::dyn_cast_if_present<TypedAttr>(operands.front())) {
    if (attr.getType() == type) {
      return state.mapResults(attr);
    }
  }

  return ErrorTree(getLoc(), "type mismatch");
}

//===----------------------------------------------------------------------===//
// ParamAssertOp
//===----------------------------------------------------------------------===//

LogicalResult ParamAssertOp::canonicalize(ParamAssertOp op,
                                          PatternRewriter &rewriter) {
  // If the condition is statically true then we can just remove this op.
  auto cond = op.getCond();
  if (auto boolCond = sugarDynCast<SIMDAttr>(cond)) {
    // Leave failing conditions, they must be diagnosed at elaboration time.
    if (!boolCond.getAsBool())
      return failure();
    rewriter.eraseOp(op);
    return success();
  }
  return failure();
}

ErrorTreeOrSuccess ParamAssertOp::interpret(ArrayRef<Attribute> operands,
                                            InterpreterState &state) {
  llvm_unreachable("kgen.param.assert interpret undefined");
}

ErrorTreeOrSuccess
ParamAssertOp::parametric_interpret(ArrayRef<Attribute> operands,
                                    ParametricInterpreterState &state) {
  Attribute cond = state.getFailableReboundAttribute(getCond());
  if (!cond)
    return ErrorTree(getLoc(), "evaluate kgen.param.assert's cond failed");

  auto resultBool = cast<SIMDAttr>(cond);
  if (!resultBool.getAsBool()) {
    Attribute message = state.getReboundAttribute(getMessage());
    return ErrorTree(getLoc(), "constraint failed: " +
                                   cast<StringAttr>(message).getValue());
  }

  return success();
}
//===----------------------------------------------------------------------===//
// CallOp
//===----------------------------------------------------------------------===//

ErrorTreeOrSuccess CallOp::interpret(ArrayRef<Attribute> operands,
                                     InterpreterState &state) {
  auto bodyOr = state.lookupFunctionBody(getCalleeSymbol());
  if (bodyOr.isError())
    return ErrorTree(getLoc(), bodyOr.takeError());
  Region &body = **bodyOr;

  if (auto err = state.callFunctionBody(body, operands))
    return err.takeError();
  return success();
}

ErrorTreeOrSuccess
CallOp::parametric_interpret(ArrayRef<Attribute> operands,
                             ParametricInterpreterState &state) {
  auto callee =
      FuncSymbolGenerator::dynCast(state.getReboundAttribute(getCallee()));

  if (!callee || !callee.isFullyBound())
    return ErrorTree(getLoc(), "cannot find callee");

  auto bodyOr = state.lookupParametricFunctionBody(callee.getSymbol());
  if (bodyOr.isError())
    return ErrorTree(getLoc(), bodyOr.takeError());
  Region &body = (*bodyOr->first);

  state.pushParamValues(callee.getParamValues(), true);
  state.pushEvalFrame(bodyOr->second, bodyOr->first, callee.getParamValues(),
                      7);
  if (auto err = state.callFunctionBody(body, operands))
    return err.takeError();

  state.setDeclBindings(bodyOr->second, callee.getParamValues());

  return success();
}

//===----------------------------------------------------------------------===//
// CallParamOp
//===----------------------------------------------------------------------===//

LogicalResult CallParamOp::canonicalize(CallParamOp op,
                                        PatternRewriter &rewriter) {
  // If the condition is a known symbol, then replace this with a kgen.call.
  auto callee = FuncSymbolGenerator::dynCast(op.getCallee());
  if (!callee || !callee.getType().isFullyBound())
    return failure();

  rewriter.replaceOpWithNewOp<CallOp>(op, op.getResultTypes(), callee,
                                      op.getOperands(), op.getTailKindAttr());
  return success();
}

ErrorTreeOrSuccess CallParamOp::interpret(ArrayRef<Attribute> operands,
                                          InterpreterState &state) {
  llvm_unreachable("kgen.call_param interpret undefined");
}

ErrorTreeOrSuccess
CallParamOp::parametric_interpret(ArrayRef<Attribute> operands,
                                  ParametricInterpreterState &state) {
  auto callee =
      FuncSymbolGenerator::dynCast(state.getReboundAttribute(getCallee()));
  if (!callee || !callee.isFullyBound())
    return ErrorTree(getLoc(), "cannot find callee");

  auto bodyOr = state.lookupParametricFunctionBody(callee.getSymbol());

  if (bodyOr.isError())
    return ErrorTree(getLoc(), bodyOr.takeError());
  Region &body = *bodyOr->first;

  state.pushParamValues(callee.getParamValues(), true);
  state.pushEvalFrame(bodyOr->second, bodyOr->first, callee.getParamValues(),
                      8);
  if (auto err = state.callFunctionBody(body, operands))
    return err.takeError();

  state.setDeclBindings(bodyOr->second, callee.getParamValues());
  return success();
}

//===----------------------------------------------------------------------===//
// CallIndirectOp
//===----------------------------------------------------------------------===//

LogicalResult CallIndirectOp::canonicalize(CallIndirectOp op,
                                           PatternRewriter &b) {
  auto create = op.getCallee().getDefiningOp<CreateFuncPtrOp>();
  if (!create)
    return b.notifyMatchFailure(op.getLoc(), "callee op is not create closure");
  // Replace this with a direct call.
  b.replaceOpWithNewOp<CallParamOp>(op, op.getResultTypes(), create.getCallee(),
                                    op.getArguments());
  return success();
}

/// Returns the callable reference held by a function pointer value, looking
/// through a fully bound function symbol generator.
static CallableSymbolAttrInterface getCallableSymbol(Attribute value) {
  if (auto callable = dyn_cast_if_present<CallableSymbolAttrInterface>(value))
    return callable;

  // TODO: we won't be needing this function after fully migration (hopefully),
  // the call-like ops should all take FuncType-d callee, and we will see a
  // plain FuncSymbolAttr that implements `CallableSymbolAttrInterface`.
  auto generator = FuncSymbolGenerator::dynCast(value);
  if (generator && generator.isFullyBound())
    return generator.getInstantiatedFuncSymbol();
  return {};
}

/// CallIndirectOp cannot conform to CallOpInterface, but is very similar since
/// we know the callee at elaboration time.
ErrorTreeOrSuccess CallIndirectOp::interpret(ArrayRef<Attribute> operands,
                                             InterpreterState &state) {
  auto callable = getCallableSymbol(operands[0]);
  if (!callable)
    return ErrorTree(getLoc(), "couldn't resolve kgen.call_indirect callee");

  auto bodyOr = state.lookupFunctionBody(callable.getSymbol());
  if (bodyOr.isError())
    return ErrorTree(getLoc(), bodyOr.takeError());

  Region &body = **bodyOr;
  if (auto err = state.callFunctionBody(body, operands.drop_front()))
    return err.takeError();
  return success();
}

ErrorTreeOrSuccess
CallIndirectOp::parametric_interpret(ArrayRef<Attribute> operands,
                                     ParametricInterpreterState &state) {
  auto callable = getCallableSymbol(operands[0]);
  if (!callable)
    return ErrorTree(getLoc(), "couldn't resolve kgen.call_indirect callee");

  auto bodyOr = state.lookupParametricFunctionBody(callable.getSymbol());
  if (bodyOr.isError())
    return ErrorTree(getLoc(), bodyOr.takeError());

  Region &body = *bodyOr->first;
  state.pushParamValues(callable.getParamValues(), true);
  state.pushEvalFrame(bodyOr->second, bodyOr->first, callable.getParamValues(),
                      9);
  if (auto err = state.callFunctionBody(body, operands.drop_front()))
    return err.takeError();

  state.setDeclBindings(bodyOr->second, callable.getParamValues());
  return success();
}

//===----------------------------------------------------------------------===//
// CreateFuncPtrOp
//===----------------------------------------------------------------------===//

ErrorTreeOrSuccess CreateFuncPtrOp::interpret(ArrayRef<Attribute> operands,
                                              InterpreterState &state) {
  return state.mapResults(getCallee());
}

ErrorTreeOrSuccess
CreateFuncPtrOp::parametric_interpret(ArrayRef<Attribute> operands,
                                      ParametricInterpreterState &state) {
  return state.mapResults(state.getReboundAttribute(getCallee()));
}

//===----------------------------------------------------------------------===//
// CostOfOp
//===----------------------------------------------------------------------===//

/// Compute cost of the given function.
static ErrorTreeOrSuccess computeCost(SymbolRefAttr func, Location loc,
                                      InterpreterState &state, int64_t &loads,
                                      int64_t &stores,
                                      MutableArrayRef<int64_t> compute,
                                      size_t depth) {
  ErrorOr<Region *> body = state.lookupFunctionBody(func);

  if (body.isError())
    return ErrorTree(loc, body.takeError());

  // Count the number of ops in the body, including parents of regions.
  ErrorTreeOrSuccess walkOutcome;

  body.get()->walk([&](Operation *op) -> WalkResult {
    // Don't count constants, terminators, and debug ops.
    if (op->hasTrait<OpTrait::ConstantLike>() ||
        op->hasTrait<OpTrait::IsTerminator>() ||
        llvm::isa_and_present<DebugInfo::DebugInfoDialect>(op->getDialect()))
      return WalkResult::advance();

    // Compute the cost of the function call descending into the function
    // upto 'maxDepth'. Currently, 'maxDepth' is set to 2, which is sufficient
    // to count pop-level operations for exponentiation.
    constexpr size_t maxDepth = 2;
    if (auto call = dyn_cast<CallOp>(op)) {
      if (depth < maxDepth) {
        auto result = computeCost(call.getCalleeSymbol(), call.getLoc(), state,
                                  loads, stores, compute, depth + 1);
        if (result.isError()) {
          walkOutcome = result.takeError();
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      }
    }

    // Count memory operations.
    if (auto memOp = dyn_cast<mlir::MemoryEffectOpInterface>(op)) {
      if (memOp.hasEffect<mlir::MemoryEffects::Read>()) {
        ++loads;
        return WalkResult::advance();
      }
      if (memOp.hasEffect<mlir::MemoryEffects::Write>()) {
        ++stores;
        return WalkResult::advance();
      }
    }

    // Count compute operations.
    ComputeKind kind = ComputeKind::Other;
    if (auto computeOp = dyn_cast<ComputeOpInterface>(op))
      kind = computeOp.getComputeKind();

    ++(compute[static_cast<int>(kind)]);

    return WalkResult::advance();
  });

  return walkOutcome;
}

ErrorTreeOrSuccess CostOfOp::interpret(ArrayRef<Attribute> operands,
                                       InterpreterState &state) {
  int64_t loads = 0, stores = 0;
  std::array<int64_t, getMaxEnumValForComputeKind() + 1> compute{};
  auto callee = FuncSymbolGenerator::dynCast(getCallee());
  if (!callee)
    return ErrorTree(getLoc(), "callee is not concrete");

  ErrorTreeOrSuccess result = computeCost(callee.getSymbol(), getLoc(), state,
                                          loads, stores, compute, /*depth=*/0);
  if (result.isError())
    return result;

  Builder builder(getContext());
  auto getComputeOpsAttr = [&builder, &compute](ComputeKind kind) {
    return builder.getIndexAttr(compute[static_cast<int>(kind)]);
  };

  return state.mapResults({builder.getIndexAttr(loads),
                           builder.getIndexAttr(stores),
                           getComputeOpsAttr(ComputeKind::Addition),
                           getComputeOpsAttr(ComputeKind::Comparison),
                           getComputeOpsAttr(ComputeKind::Division),
                           getComputeOpsAttr(ComputeKind::Multiplication),
                           getComputeOpsAttr(ComputeKind::MultiplyAdd),
                           getComputeOpsAttr(ComputeKind::Other)});
}

ErrorTreeOrSuccess
CostOfOp::parametric_interpret(ArrayRef<Attribute> operands,
                               ParametricInterpreterState &state) {
  int64_t loads = 0, stores = 0;
  std::array<int64_t, getMaxEnumValForComputeKind() + 1> compute{};
  auto callee =
      FuncSymbolGenerator::dynCast(state.getReboundAttribute(getCallee()));

  if (!callee)
    return ErrorTree(getLoc(), "callee is not found");

  ErrorTreeOrSuccess result = computeCost(callee.getSymbol(), getLoc(), state,
                                          loads, stores, compute, /*depth=*/0);
  if (result.isError())
    return result;

  Builder builder(getContext());
  auto getComputeOpsAttr = [&builder, &compute](ComputeKind kind) {
    return builder.getIndexAttr(compute[static_cast<int>(kind)]);
  };

  return state.mapResults({builder.getIndexAttr(loads),
                           builder.getIndexAttr(stores),
                           getComputeOpsAttr(ComputeKind::Addition),
                           getComputeOpsAttr(ComputeKind::Comparison),
                           getComputeOpsAttr(ComputeKind::Division),
                           getComputeOpsAttr(ComputeKind::Multiplication),
                           getComputeOpsAttr(ComputeKind::MultiplyAdd),
                           getComputeOpsAttr(ComputeKind::Other)});
}

//===----------------------------------------------------------------------===//
// IsCompileTimeOp
//===----------------------------------------------------------------------===//

ErrorTreeOrSuccess
IsRunInComptimeInterpreterOp::interpret(ArrayRef<Attribute> operands,
                                        InterpreterState &state) {
  // Always return true during interpreting time.
  return state.mapResults(SIMDAttr::getScalarBool(getContext(), true));
}

ErrorTreeOrSuccess IsRunInComptimeInterpreterOp::parametric_interpret(
    ArrayRef<Attribute> operands, ParametricInterpreterState &state) {
  // Always return true during interpreting time.
  return state.mapResults(SIMDAttr::getScalarBool(getContext(), true));
}

//===----------------------------------------------------------------------===//
// SourceLocOp
//===----------------------------------------------------------------------===//

struct SourceLoc {
  unsigned line;
  unsigned column;
  StringRef filename;
};

/// Non-negative inline counts require access to the interpreter's call stack.
static std::optional<SourceLoc>
resolveSourceLoc(int64_t inlineCount, Location loc, InterpreterState *state) {
  LocationAttr targetLocation;
  StringRef errorLocMsg;
  if (inlineCount >= 0) {
    if (!state)
      return std::nullopt;

    // Need to fetch upwards in the call stack. Requires `state`.
    // Note that "0" inline count means 1 level up.
    Operation *ancestorCallOp = state->getOrigin(inlineCount);
    if (ancestorCallOp)
      targetLocation = ancestorCallOp->getLoc();
    else
      errorLocMsg = "<unknown location in parameter context>";
  } else {
    // Need to fetch downwards in the inlined call stack. Inspect the location's
    // callsite history. Since "0" inlineCount means 1 level up, -1 inlineCount
    // means 0 levels down (i.e. outermost caller loc).
    int64_t remaining = -inlineCount;
    DebugInfo::walkLocation(loc, DebugInfo::LocWalkPolicy::CallerPriority,
                            [&](Location loc) -> WalkResult {
                              if (isa<mlir::CallSiteLoc>(loc))
                                return WalkResult::advance();
                              if (!--remaining) {
                                // If after decrementing, we get to 0, this is
                                // the location to stop at.
                                targetLocation = loc;
                                return WalkResult::interrupt();
                              }
                              return WalkResult::skip();
                            });
    if (!targetLocation)
      errorLocMsg = "<unknown inlined location>";
  }

  if (!targetLocation)
    return SourceLoc{0, 0, errorLocMsg};
  FileLineColLoc fileLoc = DebugInfo::extractSourceLoc(targetLocation);
  return SourceLoc{fileLoc.getLine(), fileLoc.getColumn(),
                   fileLoc.getFilename().getValue()};
}

LogicalResult SourceLocOp::fold(FoldAdaptor adaptor,
                                SmallVectorImpl<OpFoldResult> &results) {
  auto inlineCountIntAttr = dyn_cast<IntegerAttr>(getInlineCount());
  if (!inlineCountIntAttr)
    return failure();

  auto loc = resolveSourceLoc(inlineCountIntAttr.getInt(), getLoc(), nullptr);
  if (!loc)
    return failure();

  Builder b(getContext());
  auto handle =
      MemoryHandleAttr::getNullTerminated(b.getStringAttr(loc->filename));
  results.append({b.getIndexAttr(loc->line), b.getIndexAttr(loc->column),
                  MemRefAttr::getConstGlobal(handle, getFileName().getType()),
                  b.getIndexAttr(loc->filename.size())});
  return success();
}

static ErrorTreeOrSuccess interpretSourceLoc(SourceLocOp op,
                                             int64_t inlineCount,
                                             InterpreterState &state) {
  auto loc = *resolveSourceLoc(inlineCount, op.getLoc(), &state);
  Builder b(op.getContext());
  auto handle =
      MemoryHandleAttr::getNullTerminated(b.getStringAttr(loc.filename));
  auto addr = state.mapConstGlobalMemory(handle);
  if (addr.isError())
    return ErrorTree(op.getLoc(), addr.takeError());
  return state.mapResults(
      {b.getIndexAttr(loc.line), b.getIndexAttr(loc.column),
       PointerAttr::get(op.getContext(), *addr, op.getFileName().getType()),
       b.getIndexAttr(loc.filename.size())});
}

ErrorTreeOrSuccess SourceLocOp::interpret(ArrayRef<Attribute> operands,
                                          InterpreterState &state) {
  // The inline count must be an immediate at interpretation time.
  auto inlineCountIntAttr = dyn_cast<IntegerAttr>(getInlineCount());
  if (!inlineCountIntAttr)
    return ErrorTree(getLoc(), Error("inlineCount must be an "
                                     "integer immediate"));

  return interpretSourceLoc(*this, inlineCountIntAttr.getInt(), state);
}

ErrorTreeOrSuccess
SourceLocOp::parametric_interpret(ArrayRef<Attribute> operands,
                                  ParametricInterpreterState &state) {
  // The inline count must be an immediate at interpretation time.
  Attribute inlineCount = state.getReboundAttribute(getInlineCount());
  auto inlineCountIntAttr = dyn_cast<IntegerAttr>(inlineCount);
  if (!inlineCountIntAttr)
    return ErrorTree(getLoc(), Error("inlineCount must be an "
                                     "integer immediate"));

  return interpretSourceLoc(*this, inlineCountIntAttr.getInt(), state);
}

//===----------------------------------------------------------------------===//
// UntaggedUnionInitOp
//===----------------------------------------------------------------------===//

static ErrorTreeOrSuccess initializeUnion(Location loc, Attribute operand,
                                          InterpreterState &state) {
  auto pointer = cast<PointerAttr>(operand);
  auto type = cast<UntaggedUnionType>(
      cast<PointerType>(pointer.getType()).getElementType());
  auto size = type.getTypeSize(state.getTarget());
  if (!size)
    return ErrorTree(loc, "cannot initialize unresolved untagged union field");
  if (*size == 0)
    return success();
  auto memory = state.getWritableMemory(pointer.getAddr(), *size);
  if (memory.isError())
    return ErrorTree(loc, memory.takeError());
  memset(*memory, 0, *size);
  return success();
}

ErrorTreeOrSuccess UntaggedUnionInitOp::interpret(ArrayRef<Attribute> operands,
                                                  InterpreterState &state) {
  return initializeUnion(getLoc(), operands.front(), state);
}

ErrorTreeOrSuccess
UntaggedUnionInitOp::parametric_interpret(ArrayRef<Attribute> operands,
                                          ParametricInterpreterState &state) {
  return initializeUnion(getLoc(), state.getReboundAttribute(operands.front()),
                         state);
}

//===----------------------------------------------------------------------===//
// VariantCreateOp
//===----------------------------------------------------------------------===//

OpFoldResult VariantCreateOp::fold(FoldAdaptor adaptor) {
  if (auto value = llvm::cast_if_present<TypedAttr>(adaptor.getOperand()))
    if (getOperand().getType() == value.getType())
      return VariantAttr::get(value, getIndex(), getType());

  // Canonicalize `kgen.variant.create(kgen.variant.get(x, n), n) -> x`
  auto takeOp = getOperand().getDefiningOp<VariantGetOp>();
  if (takeOp && takeOp.getIndex() == getIndex() &&
      takeOp.getOperand().getType() == getType())
    return takeOp.getOperand();

  return {};
}

ErrorTreeOrSuccess VariantCreateOp::interpret(ArrayRef<Attribute> operands,
                                              InterpreterState &state) {
  return state.interpretOpWithFolder(this->getOperation(), operands);
}

ErrorTreeOrSuccess
VariantCreateOp::parametric_interpret(ArrayRef<Attribute> operands,
                                      ParametricInterpreterState &state) {
  if (auto value = llvm::cast_if_present<TypedAttr>(operands.front())) {
    auto type = state.getReboundType(cast<TypedAttr>(operands[0]).getType());
    auto resultType = cast<VariantType>(state.getReboundType(getType()));
    if (type == value.getType()) {
      return state.mapResults(VariantAttr::get(value, getIndex(), resultType));
    }
  }

  return ErrorTree(getLoc(), "cannot interpret kgen.variant.create");
}

//===----------------------------------------------------------------------===//
// VariantIsOp
//===----------------------------------------------------------------------===//

OpFoldResult VariantIsOp::fold(FoldAdaptor adaptor) {
  if (auto variant = dyn_cast_if_present<VariantAttr>(adaptor.getVariant()))
    return SIMDAttr::getScalarBool(getContext(),
                                   variant.getIndex() == getIndex());

  if (auto createOp = getOperand().getDefiningOp<VariantCreateOp>())
    return SIMDAttr::getScalarBool(getContext(),
                                   createOp.getIndex() == getIndex());

  return {};
}

//===----------------------------------------------------------------------===//
// VariantGetOp
//===----------------------------------------------------------------------===//

OpFoldResult VariantGetOp::fold(FoldAdaptor adaptor) {
  if (auto variant = dyn_cast_if_present<VariantAttr>(adaptor.getVariant())) {
    // If the variant value type is not equal to the result type, this is
    // undefined behaviour.
    if (variant.getValue().getType() != getType())
      return {};
    return variant.getValue();
  }

  // Canonicalize `kgen.variant.get(kgen.variant.create(x)) -> x`.
  auto create = getVariant().getDefiningOp<VariantCreateOp>();
  if (!create || create.getOperand().getType() != getType() ||
      create.getIndex() != getIndex())
    return {};
  return create.getOperand();
}

ErrorTreeOrSuccess VariantGetOp::interpret(ArrayRef<Attribute> operands,
                                           InterpreterState &state) {
  return state.interpretOpWithFolder(this->getOperation(), operands);
}

ErrorTreeOrSuccess
VariantGetOp::parametric_interpret(ArrayRef<Attribute> operands,
                                   ParametricInterpreterState &state) {
  if (auto variant = dyn_cast_if_present<VariantAttr>(operands.front())) {
    //// If the variant value type is not equal to the result type, this is
    //// undefined behaviour.
    // if (variant.getValue().getType() != state.getReboundType(getType()))
    return state.mapResults(variant.getValue());
  }
  return ErrorTree(getLoc(), "input ill formed");
}

//===----------------------------------------------------------------------===//
// StructCreateOp
//===----------------------------------------------------------------------===//

static StructAttr foldStructCreateConstant(StructType resultType,
                                           ArrayRef<Attribute> operands) {
  SmallVector<TypedAttr> values;
  values.reserve(operands.size());
  for (Attribute operand : operands) {
    auto value = llvm::cast_if_present<TypedAttr>(operand);
    if (!value)
      return {};
    values.push_back(value);
  }
  return StructAttr::get(values, resultType);
}

static Value foldTrivialStructCopy(StructCreateOp op) {
  // Fold `create(%x[0], %x[1], %x[2]) -> %x` where `%x` has the same type.
  // An empty create would have been folded above.
  auto getSourceContainer = [&](unsigned idx, Value operand) -> Value {
    auto extract = operand.getDefiningOp<StructExtractOp>();
    if (!extract || extract.getIndices().size() != 1)
      return {};
    auto indexAttr = dyn_cast<IntegerAttr>(extract.getIndexAt(0));
    if (!indexAttr)
      return {}; // Parametric index, can't fold.
    if (indexAttr.getInt() == idx &&
        extract.getContainer().getType() == op.getType())
      return extract.getContainer();
    return {};
  };
  Value container = getSourceContainer(0, op.getOperands().front());
  if (!container)
    return {};
  for (auto [idx, operand] :
       llvm::enumerate(llvm::drop_begin(op.getOperands())))
    if (getSourceContainer(idx + 1, operand) != container)
      return {};
  return container;
}

OpFoldResult StructCreateOp::fold(FoldAdaptor adaptor) {
  if (StructAttr cst =
          foldStructCreateConstant(getType(), adaptor.getOperands()))
    return cst;
  if (Value container = foldTrivialStructCopy(*this))
    return container;

  return {};
}

/// The struct `extract` reads and the whole chain it takes to its element,
/// with a parent extract folded in. Folding a parent whose own chain does not
/// resolve is caught by the caller, which infers a result type from the chain.
static std::pair<TypedValue<StructType>, SmallVector<Attribute>>
flattenExtractChain(StructExtractOp extract) {
  SmallVector<Attribute> indices(extract.getIndices().getValue());
  TypedValue<StructType> container = extract.getContainer();
  while (auto parent = container.getDefiningOp<StructExtractOp>()) {
    ArrayRef<Attribute> above = parent.getIndices().getValue();
    indices.insert(indices.begin(), above.begin(), above.end());
    container = parent.getContainer();
  }
  return {container, std::move(indices)};
}

LogicalResult StructCreateOp::canonicalize(StructCreateOp op,
                                           PatternRewriter &rewriter) {
  // A struct rebuilt field by field out of one it already holds. Before:
  //   %a = kgen.struct.extract %x[p][0]
  //   %b = kgen.struct.extract %x[p][1]
  //   %r = kgen.struct.create(%a, %b)
  // After:
  //   %r = kgen.struct.extract %x[p]
  // This is the chain form of the copy `fold` elides, which only sees a
  // one-level extract.
  if (op.getElements().empty())
    return failure();
  auto first = op.getElements().front().getDefiningOp<StructExtractOp>();
  if (!first)
    return failure();

  auto [container, firstChain] = flattenExtractChain(first);
  if (firstChain.size() < 2)
    return failure();
  ArrayRef<Attribute> prefix = ArrayRef<Attribute>(firstChain).drop_back();

  for (auto [field, element] : llvm::enumerate(op.getElements())) {
    auto extract = element.getDefiningOp<StructExtractOp>();
    if (!extract)
      return failure();
    auto [elementContainer, chain] = flattenExtractChain(extract);
    if (elementContainer != container || chain.size() != prefix.size() + 1 ||
        ArrayRef<Attribute>(chain).drop_back() != prefix) {
      return failure();
    }
    auto last = dyn_cast<IntegerAttr>(chain.back());
    if (!last || last.getInt() != static_cast<int64_t>(field))
      return failure();
  }

  // Every field is accounted for only when the struct the prefix reaches is
  // the one being rebuilt.
  if (StructExtractOp::inferResultType(container.getType(), prefix) !=
      op.getType())
    return failure();

  rewriter.replaceOpWithNewOp<StructExtractOp>(op, op.getType(), container,
                                               prefix);
  return success();
}

ErrorTreeOrSuccess StructCreateOp::interpret(ArrayRef<Attribute> operands,
                                             InterpreterState &state) {
  return state.interpretOpWithFolder(this->getOperation(), operands);
}

ErrorTreeOrSuccess
StructCreateOp::parametric_interpret(ArrayRef<Attribute> operands,
                                     ParametricInterpreterState &state) {
  if (StructAttr cst = foldStructCreateConstant(
          cast<StructType>(state.getReboundType(getType())), operands)) {
    return state.mapResults(cst);
  }

  return ErrorTree(getLoc(), "can't interpret POP::StructCreateOp");
}

//===----------------------------------------------------------------------===//
// StructConcatOp
//===----------------------------------------------------------------------===//

static StructAttr foldStructConcatConstant(StructType resultType,
                                           ArrayRef<Attribute> operands) {
  SmallVector<TypedAttr> values;
  for (Attribute operand : operands) {
    auto value = dyn_cast_if_present<StructAttr>(operand);
    if (!value)
      return {};
    llvm::append_range(values, value.getValues());
  }
  return StructAttr::get(values, resultType);
}

OpFoldResult StructConcatOp::fold(FoldAdaptor adaptor) {
  if (getNumOperands() == 1 && getStructs().front().getType() == getType()) {
    if (Attribute operand = adaptor.getStructs().front())
      return operand;
    return getStructs().front();
  }
  if (!getType().getVariadicIfResolved())
    return {};
  return foldStructConcatConstant(getType(), adaptor.getOperands());
}

ErrorTreeOrSuccess StructConcatOp::interpret(ArrayRef<Attribute> operands,
                                             InterpreterState &state) {
  return state.interpretOpWithFolder(this->getOperation(), operands);
}

ErrorTreeOrSuccess
StructConcatOp::parametric_interpret(ArrayRef<Attribute> operands,
                                     ParametricInterpreterState &state) {
  auto resultType = cast<StructType>(state.getReboundType(getType()));
  if (resultType.getVariadicIfResolved()) {
    if (StructAttr cst = foldStructConcatConstant(resultType, operands))
      return state.mapResults(cst);
  }
  return ErrorTree(getLoc(), "can't interpret KGEN::StructConcatOp");
}

//===----------------------------------------------------------------------===//
// StructExtractOp
//===----------------------------------------------------------------------===//

/// Apply `indices` to a constant struct, one level at a time.
static TypedAttr foldStructExtractConstant(TypedAttr container,
                                           ArrayAttr indices) {
  TypedAttr current = container;
  for (Attribute index : indices) {
    auto intAttr = dyn_cast<IntegerAttr>(index);
    if (!intAttr)
      return {};
    current = StructExtractAttr::get(current, intAttr.getInt());
  }
  return current;
}

OpFoldResult StructExtractOp::fold(FoldAdaptor adaptor) {
  if (auto container = adaptor.getContainer()) {
    if (TypedAttr folded =
            foldStructExtractConstant(cast<TypedAttr>(container), getIndices()))
      return folded;
  }

  // A one-level extract of a struct built here is the field that built it.
  if (getIndices().size() != 1)
    return {};
  auto index = dyn_cast<IntegerAttr>(getIndices()[0]);
  if (!index)
    return {};
  if (auto structCreate = getOperand().getDefiningOp<StructCreateOp>())
    return structCreate.getOperand(index.getInt());
  return {};
}

LogicalResult StructExtractOp::canonicalize(StructExtractOp op,
                                            PatternRewriter &rewriter) {
  // A chain that starts at a struct built here reads a field that struct was
  // given, so take the rest of the chain from that field instead. `fold`
  // does this for a one-level extract, which is all it can return.
  if (auto create = op.getContainer().getDefiningOp<StructCreateOp>();
      create && op.getIndices().size() > 1) {
    auto first = dyn_cast<IntegerAttr>(op.getIndices()[0]);
    if (first &&
        static_cast<uint64_t>(first.getInt()) < create.getElements().size()) {
      rewriter.replaceOpWithNewOp<StructExtractOp>(
          op, op.getType(), create.getElements()[first.getInt()],
          op.getIndices().getValue().drop_front());
      return success();
    }
  }

  auto parent = op.getContainer().getDefiningOp<StructExtractOp>();
  // A parent with other users stays alive after the merge, so folding it in
  // would add an extraction instead of removing one.
  if (!parent || !parent->hasOneUse())
    return failure();

  SmallVector<Attribute> indices(parent.getIndices().getValue());
  llvm::append_range(indices, op.getIndices().getValue());

  // Merge only a chain whose every level is a concrete struct, which is what
  // the merged op's own result type has to be inferred from.
  if (inferResultType(parent.getContainer().getType(), indices) != op.getType())
    return failure();

  rewriter.replaceOpWithNewOp<StructExtractOp>(op, op.getType(),
                                               parent.getContainer(), indices);
  return success();
}

ErrorTreeOrSuccess StructExtractOp::interpret(ArrayRef<Attribute> operands,
                                              InterpreterState &state) {
  return state.interpretOpWithFolder(this->getOperation(), operands);
}

ErrorTreeOrSuccess
StructExtractOp::parametric_interpret(ArrayRef<Attribute> operands,
                                      ParametricInterpreterState &state) {
  auto structValue = cast<TypedAttr>(operands.front());
  for (Attribute indexAttr : getIndices()) {
    auto index =
        dyn_cast_or_null<IntegerAttr>(state.getReboundAttribute(indexAttr));
    if (!index) {
      return ErrorTree(getLoc(), "cannot resolve parametric index '" +
                                     debugString(indexAttr) +
                                     "' to a constant");
    }

    auto structType = dyn_cast<StructType>(structValue.getType());
    if (!structType)
      return ErrorTree(getLoc(), "cannot extract from unresolved struct type");
    auto elementTypes = structType.getElementTypes();
    if (!elementTypes)
      return ErrorTree(getLoc(), "cannot extract from unresolved struct type");

    size_t idx = index.getInt();
    if (idx >= elementTypes->size()) {
      return ErrorTree(getLoc(), "struct extract index " + Twine(idx).str() +
                                     " is out of bounds for struct with " +
                                     Twine(elementTypes->size()).str() +
                                     " elements");
    }

    structValue = StructExtractAttr::get(structValue, idx);
  }
  return state.mapResults(structValue);
}

//===----------------------------------------------------------------------===//
// StructReplaceOp
//===----------------------------------------------------------------------===//

/// Insert `value` into a constant struct at the element `indices` reaches,
/// rebuilding each level on the way back out.
static StructAttr foldStructReplaceConstant(StructAttr container,
                                            ArrayRef<Attribute> indices,
                                            TypedAttr value,
                                            StructType resultType) {
  size_t field = cast<IntegerAttr>(indices.front()).getInt();
  SmallVector<TypedAttr> values(container.getValues());
  if (field >= values.size())
    return {};

  if (indices.size() > 1) {
    auto inner = dyn_cast<StructAttr>(values[field]);
    if (!inner)
      return {};
    value = foldStructReplaceConstant(inner, indices.drop_front(), value,
                                      cast<StructType>(inner.getType()));
    if (!value)
      return {};
  }

  values[field] = value;
  return StructAttr::get(values, resultType);
}

OpFoldResult StructReplaceOp::fold(FoldAdaptor adaptor) {
  auto value = llvm::cast_if_present<TypedAttr>(adaptor.getValue());
  auto container = dyn_cast_if_present<StructAttr>(adaptor.getContainer());
  if (!value || !container)
    return {};
  return foldStructReplaceConstant(container, getIndices().getValue(), value,
                                   getType());
}

LogicalResult StructReplaceOp::canonicalize(StructReplaceOp op,
                                            PatternRewriter &rewriter) {
  // An update of a nested field is built as a read, an inner update and a
  // write back. Before:
  //   %f = kgen.struct.extract %c[i]
  //   %g = kgen.struct.replace %v, %f[j]
  //   %r = kgen.struct.replace %g, %c[i]
  // After:
  //   %r = kgen.struct.replace %v, %c[i][j]
  // The extract stays for its other users, if it has any.
  auto inner = op.getValue().getDefiningOp<StructReplaceOp>();
  if (!inner || !inner->hasOneUse())
    return failure();
  auto extract = inner.getContainer().getDefiningOp<StructExtractOp>();
  if (!extract || extract.getContainer() != op.getContainer() ||
      extract.getIndices() != op.getIndices())
    return failure();

  SmallVector<Attribute> indices(op.getIndices().getValue());
  llvm::append_range(indices, inner.getIndices().getValue());
  rewriter.replaceOpWithNewOp<StructReplaceOp>(
      op, op.getType(), inner.getValue(), op.getContainer(),
      rewriter.getArrayAttr(indices));
  return success();
}

ErrorTreeOrSuccess StructReplaceOp::interpret(ArrayRef<Attribute> operands,
                                              InterpreterState &state) {
  return state.interpretOpWithFolder(this->getOperation(), operands);
}

ErrorTreeOrSuccess
StructReplaceOp::parametric_interpret(ArrayRef<Attribute> operands,
                                      ParametricInterpreterState &state) {
  auto value = llvm::cast_if_present<TypedAttr>(operands[0]);
  auto container = dyn_cast_if_present<StructAttr>(operands[1]);
  if (!value || !container)
    return ErrorTree(getLoc(), "input ill formed");
  StructAttr result = foldStructReplaceConstant(
      container, getIndices().getValue(), value,
      cast<StructType>(state.getReboundType(getType())));
  if (!result)
    return ErrorTree(getLoc(), "input ill formed");
  return state.mapResults(result);
}

//===----------------------------------------------------------------------===//
// StructGEPOp
//===----------------------------------------------------------------------===//

OpFoldResult StructGEPOp::fold(FoldAdaptor adaptor) {
  // Fold identity case: when container and result types are the same.
  // This can happen for single-element structs that get flattened during
  // type lowering - the struct type is replaced with its element type,
  // making the GEP a no-op.
  if (getContainer().getType() == getType())
    return getContainer();
  return {};
}

LogicalResult StructGEPOp::canonicalize(StructGEPOp op,
                                        PatternRewriter &rewriter) {
  auto parent = op.getContainer().getDefiningOp<StructGEPOp>();
  // A parent any other op reads stays alive after the merge, so folding it in
  // would add an address computation instead of removing one. A parent every
  // gep absorbs in turn dies with the last of them.
  if (!parent || !llvm::all_of(parent->getUsers(), llvm::IsaPred<StructGEPOp>))
    return failure();

  SmallVector<Attribute> indices(parent.getIndices().getValue());
  llvm::append_range(indices, op.getIndices().getValue());

  // Merge only a chain whose every level is a concrete struct, which leaves
  // out an identity hop over a flattened single-element struct.
  if (inferResultType(parent.getContainer().getType(), indices) != op.getType())
    return failure();

  rewriter.replaceOpWithNewOp<StructGEPOp>(op, op.getType(),
                                           parent.getContainer(), indices);
  return success();
}

/// Resolve each index of `op` to a concrete integer through `resolveIndex`.
static std::optional<SmallVector<int64_t>>
resolveStructGEPIndices(StructGEPOp op,
                        llvm::function_ref<Attribute(Attribute)> resolveIndex) {
  SmallVector<int64_t> indices;
  for (Attribute index : op.getIndices()) {
    auto intAttr = dyn_cast_if_present<IntegerAttr>(resolveIndex(index));
    if (!intAttr)
      return std::nullopt;
    indices.push_back(intAttr.getInt());
  }
  return indices;
}

ErrorTreeOrSuccess StructGEPOp::interpret(ArrayRef<Attribute> operands,
                                          InterpreterState &state) {
  auto ptr = dyn_cast_if_present<PointerAttr>(operands.front());
  std::optional<SmallVector<int64_t>> indices =
      resolveStructGEPIndices(*this, [](Attribute a) { return a; });
  if (!ptr || !indices)
    return ErrorTree(getLoc(), "non-constant inputs");

  ErrorOr<int64_t> offset = structGEPOffset(
      getContainer().getType().getElementType(), *indices, state.getTarget());
  if (offset.isError())
    return ErrorTree(getLoc(), offset.takeError());
  return state.mapResults(
      PointerAttr::get(ptr.getAddr() + offset.takeValue(), getType()));
}

ErrorTreeOrSuccess
StructGEPOp::parametric_interpret(ArrayRef<Attribute> operands,
                                  ParametricInterpreterState &state) {
  auto ptr = dyn_cast_if_present<PointerAttr>(operands.front());
  std::optional<SmallVector<int64_t>> indices = resolveStructGEPIndices(
      *this, [&](Attribute a) { return state.getReboundAttribute(a); });
  if (!ptr || !indices)
    return ErrorTree(getLoc(), "non-constant inputs");

  Type containerElementType =
      cast<KGEN::PointerType>(cast<TypedAttr>(operands[0]).getType())
          .getElementType();
  ErrorOr<int64_t> offset =
      structGEPOffset(containerElementType, *indices, state.getTarget());
  if (offset.isError())
    return ErrorTree(getLoc(), offset.takeError());
  return state.mapResults(PointerAttr::get(ptr.getAddr() + offset.takeValue(),
                                           state.getReboundType(getType())));
}

//===----------------------------------------------------------------------===//
// StructLoadIndirectOp
//===----------------------------------------------------------------------===//

ErrorTreeOrSuccess StructLoadIndirectOp::interpret(ArrayRef<Attribute> operands,
                                                   InterpreterState &state) {
  if (auto structValue = dyn_cast<StructAttr>(operands[0])) {
    auto variadic = getType().getVariadicIfResolved();
    if (!variadic)
      return ErrorTree(getLoc(), "unknown type list");
    ArrayRef<TypedAttr> typeElts = variadic.getValues();

    SmallVector<TypedAttr> values;
    for (auto [ptr, type] : llvm::zip(structValue.getValues(), typeElts)) {
      ErrorOr<Attribute> result = state.readAttributeFromPointer(
          ptr, cast<TypeParamAttr>(type).getMlirType());
      if (result.isError())
        return ErrorTree(getLoc(), result.takeError());
      values.push_back(cast<TypedAttr>(result.takeValue()));
    }
    return state.mapResults(StructAttr::get(values, getType()));
  }
  return ErrorTree(getLoc(), "non-constant inputs");
}

ErrorTreeOrSuccess
StructLoadIndirectOp::parametric_interpret(ArrayRef<Attribute> operands,
                                           ParametricInterpreterState &state) {
  if (auto structValue = dyn_cast<StructAttr>(operands[0])) {
    auto structType = cast<StructType>(state.getReboundType(getType()));
    auto variadic = structType.getVariadicIfResolved();

    if (!variadic)
      return ErrorTree(getLoc(), "unknown type list");
    ArrayRef<TypedAttr> typeElts = variadic.getValues();

    SmallVector<TypedAttr> values;
    for (auto [ptr, type] : llvm::zip(structValue.getValues(), typeElts)) {
      ErrorOr<Attribute> result = state.readAttributeFromPointer(
          ptr, cast<TypeParamAttr>(type).getMlirType());
      if (result.isError())
        return ErrorTree(getLoc(), result.takeError());
      values.push_back(cast<TypedAttr>(result.takeValue()));
    }
    return state.mapResults(StructAttr::get(values, structType));
  }
  return ErrorTree(getLoc(), "non-constant inputs");
}

//===----------------------------------------------------------------------===//
// CodeGenReachableOp
//===----------------------------------------------------------------------===//

LogicalResult CodeGenReachableOp::canonicalize(CodeGenReachableOp op,
                                               PatternRewriter &rewriter) {
  auto cond = op.getCond();
  if (auto intCond = dyn_cast<IntegerAttr>(cond)) {
    if (intCond.getValue().isZero())
      return failure();
    rewriter.eraseOp(op);
    return success();
  }
  return failure();
}

ErrorTreeOrSuccess CodeGenReachableOp::interpret(ArrayRef<Attribute> operands,
                                                 InterpreterState &state) {
  return success();
}

ErrorTreeOrSuccess
CodeGenReachableOp::parametric_interpret(ArrayRef<Attribute> operands,
                                         ParametricInterpreterState &state) {
  return success();
}
