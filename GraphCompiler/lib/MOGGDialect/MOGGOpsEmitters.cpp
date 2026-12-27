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
// This file emits the MOGG dialect operations as Mojo text.
//
//===----------------------------------------------------------------------===//
#include "GraphCompiler/Conversion/ParameterInference.h"
#include "GraphCompiler/Interfaces/EmitMojoState.h"
#include "GraphCompiler/Interfaces/LoweringState.h"
#include "GraphCompiler/MGPDialect/Dialect/MGPOps.h"
#include "GraphCompiler/MGPDialect/Dialect/MGPTypes.h"
#include "GraphCompiler/MGPDialect/Dialect/MGPUtils.h"
#include "GraphCompiler/MODialect/MODevices.h"
#include "GraphCompiler/MODialect/MOOps.h"
#include "GraphCompiler/MODialect/ShapeFunctions.h"
#include "GraphCompiler/MOGGDialect/Analysis/KernelDeclAdaptor.h"
#include "GraphCompiler/MOGGDialect/Analysis/MojoRegistry.h"
#include "GraphCompiler/MOGGDialect/MOGGOps.h"
#include "GraphCompiler/MOGGDialect/Support/AsmSyntax.h"
#include "GraphCompiler/MOGGDialect/Support/EmitMojoDeclarativeCall.h"
#include "GraphCompiler/MOGGDialect/Support/FusionUtils.h"
#include "GraphCompiler/MOGGDialect/Support/LegacyTileMojoTraits.h"
#include "GraphCompiler/MOGGDialect/Support/MojoBuilder.h"
#include "GraphCompiler/MOGGDialect/Support/MojoIdentifiers.h"
#include "GraphCompiler/MOGGDialect/Support/MojoTraits.h"
#include "GraphCompiler/MOGGDialect/Support/ProfileScopeLabels.h"
#include "GraphCompiler/MOGGDialect/Support/SymbolNames.h"
#include "GraphCompiler/MOSHDialect/MOSHAttrs.h"
#include "MLRT/Driver/DeviceContext/DeviceContext.h"
#include "MLRT/GraphRT/GRTDialect/GRTOps.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/KGENUtils.h"
#include "Mojo/POPDialect/POPOps.h"
#include "Mojo/POPDialect/POPTypes.h"
#include "Mojo/Support/NameMangling.h"
#include "Support/AssertStream.h"
#include "Support/DeviceSpecs.h"
#include "Support/MDialect/ParserUtils.h"
#include "mlir/Dialect/Index/IR/IndexOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/FormatVariadic.h"
#include <cmath>
#include <cstdlib>
#include <future>
#include <vector>

using namespace M;
using namespace MOGG;

//===----------------------------------------------------------------------===//
// MOGG CallOp
//===----------------------------------------------------------------------===//

// Returns the fully-qualified Mojo source name for a PrimitiveDeclOp, which
// ImportPackages stores as its sym_name.
static llvm::StringRef primitiveMojoName(PrimitiveDeclOp decl) {
  return decl.getSymNameAttr().strref();
}

// Resolves `op`'s call to the `kind` entry point of `adaptor`'s kernel,
// inferring the parameters from `op` and `kernelParams`. Every call to a
// kernel's `execute`, `build_graph`, `execute_configuration`, `execute_device`
// or `workspace_size` resolves here, so they infer parameters the same way. Two
// calls don't: an elementwise kernel's (`emitElementwiseCallExpr`) infers its
// dtype from its output and calls a free function, and a shape function's
// (`CallShapeOp::emitMojo`) infers against a `ShapeFunctionDeclOp`, which isn't
// a kernel.
static FailureOr<KernelCallee>
resolveKernelCallee(Operation *op, EmitMojoState &state,
                    KernelDeclAdaptor &adaptor, KernelFunctionKind kind,
                    DictionaryAttr kernelParams) {
  const KernelDeclFunctionAdaptor &fn = *adaptor.getFunction(kind);
  auto params = inferKernelParameters(adaptor, kind, [&](StringRef paramName) {
    return state.inferDefaultKernelParamValue(op, paramName, kernelParams);
  });
  if (params.isError()) {
    op->emitError() << "Failed to infer all the parameters of '"
                    << fn.fullyResolvedName.strref()
                    << "': " << params.takeError();
    return failure();
  }
  auto [kernel, method] =
      EmitMojoState::splitFunctionName(fn.fullyResolvedName.strref());
  return KernelCallee{kernel[params->structParameters].get(method),
                      std::move(params->functionParameters)};
}

LogicalResult CallBuildGraphOp::emitMojo(EmitMojoState &state) {
  // Mirrors CallExecuteOp::emitMojo, but selects the kernel's `build_graph`
  // function, appends the device-graph builder as the launch argument (in place
  // of the device context), and captures the recorded node handle as the op's
  // result.
  KernelDeclOp buildGraphKernelDecl =
      state.registry.lookupKernelBySymName(getCallee());

  KernelDeclAdaptor buildGraphAdaptor(buildGraphKernelDecl);
  if (!buildGraphAdaptor.buildGraphFunction)
    return emitOpError("kernel '")
           << getCallee() << "' has no 'build_graph' function";

  // Collect kernel I/Os: DPS outputs, then inputs (mirroring `execute`).
  auto kernelOperands = llvm::map_to_vector(
      getOutputs(), [&](Value val) { return state.getMojoValueFor(val); });

  for (Value input : getInputs())
    kernelOperands.push_back(state.getMojoValueFor(input));

  // The launch argument is the device-graph builder (not a context).
  kernelOperands.push_back(state.getMojoValueFor(getGraphBuilder()));

  FailureOr<KernelCallee> buildGraph =
      resolveKernelCallee(*this, state, buildGraphAdaptor,
                          KernelFunctionKind::BuildGraph, getKernelParamAttr());
  if (failed(buildGraph))
    return failure();

  // `build_graph` records the dispatch into the builder; ordering comes from
  // the enclosing `mgp.device_graph.dependencies` op, so this is a void call.
  state.file->call(buildGraph->function, buildGraph->parameters,
                   kernelOperands);
  state.genAllKeepAliveStatements();
  return success();
}

//===----------------------------------------------------------------------===//
// Error context helpers (used by FuncOp and AsyncErrorOp)
//===----------------------------------------------------------------------===//

/// Collect source notes (Python stack traces) from a location tree. Source
/// notes are StringAttr metadata on FusedLoc nodes, set by
/// AttachPythonStackTraces.
static SmallVector<StringRef> collectSourceNotes(Location rootLoc) {
  llvm::SetVector<StringRef> notes;
  mlir::AttrTypeWalker walker;
  walker.addWalk([&](mlir::FusedLoc loc) {
    if (auto metadata = dyn_cast_if_present<StringAttr>(loc.getMetadata()))
      if (auto val = metadata.getValue(); !val.empty())
        notes.insert(metadata.getValue());
  });
  walker.walk<mlir::WalkOrder::PreOrder>(rootLoc);
  return notes.takeVector();
}

/// Parse a single Python traceback frame line of the form:
///   File "path/to/file.py", line 42, in func_name
/// into a compact "last/components.py:42:func_name" representation, keeping
/// only the trailing `numComponents` path segments.
static std::string compactFrame(StringRef frameLine,
                                unsigned numComponents = 3) {
  // Expected format: `  File "<path>", line <N>, in <func>`
  auto filePos = frameLine.find("File \"");
  if (filePos == StringRef::npos)
    return "";
  StringRef afterFile = frameLine.substr(filePos + 6); // skip `File "`
  auto quoteEnd = afterFile.find('"');
  if (quoteEnd == StringRef::npos)
    return "";
  StringRef fullPath = afterFile.substr(0, quoteEnd);
  StringRef rest = afterFile.substr(quoteEnd + 1); // after closing quote

  // Extract line number: `, line <N>`
  auto linePos = rest.find("line ");
  StringRef lineNo;
  if (linePos != StringRef::npos) {
    StringRef afterLine = rest.substr(linePos + 5);
    lineNo = afterLine.take_while([](char c) { return c >= '0' && c <= '9'; });
  }

  // Extract function name: `, in <func>`
  StringRef func;
  auto inPos = rest.find(", in ");
  if (inPos != StringRef::npos) {
    func = rest.substr(inPos + 5).trim();
  }

  // Keep only the last N path components.
  SmallVector<StringRef, 8> components;
  fullPath.split(components, '/');
  unsigned start =
      components.size() > numComponents ? components.size() - numComponents : 0;
  std::string shortPath;
  llvm::raw_string_ostream pathOs(shortPath);
  for (unsigned i = start; i < components.size(); ++i) {
    if (i > start)
      pathOs << '/';
    pathOs << components[i];
  }

  std::string result;
  llvm::raw_string_ostream os(result);
  os << shortPath;
  if (!lineNo.empty())
    os << ':' << lineNo;
  if (!func.empty())
    os << ':' << func;
  return result;
}

/// Return the maximum number of Python stack frames to include in NVTX trace
/// detail strings. Configurable via MODULAR_TRACE_MAX_FRAMES (default 10).
static unsigned getTraceMaxFrames() {
  static unsigned cached = [] {
    if (const char *env = std::getenv("MODULAR_TRACE_MAX_FRAMES")) {
      int val = std::atoi(env);
      if (val > 0)
        return static_cast<unsigned>(val);
    }
    return 10u;
  }();
  return cached;
}

/// Collect source notes for NVTX trace detail strings, each trace cut to its
/// bottom N frames (MODULAR_TRACE_MAX_FRAMES, default 10) in `path:line:func`
/// form. Non-empty only if `max-debug.source-tracebacks` was enabled at graph
/// construction (e.g. `MODULAR_DEBUG=source-tracebacks`).
static std::string collectCompactSourceNotes(Location rootLoc) {
  unsigned maxFrames = getTraceMaxFrames();
  auto notes = collectSourceNotes(rootLoc);
  if (notes.empty())
    return "";

  std::string result;
  llvm::raw_string_ostream os(result);

  for (auto note : notes) {
    // Parse all frames from the traceback, then take the bottom N.
    SmallVector<std::string, 8> frames;
    StringRef remaining = note;
    while (!remaining.empty()) {
      auto [line, rest] = remaining.split('\n');
      if (line.contains("File \""))
        if (auto compact = compactFrame(line); !compact.empty())
          frames.push_back(std::move(compact));
      remaining = rest;
    }

    unsigned start = frames.size() > maxFrames ? frames.size() - maxFrames : 0;
    for (unsigned i = start; i < frames.size(); ++i) {
      if (i > start)
        os << '\n';
      os << frames[i];
    }
    if (!frames.empty())
      os << '\n';
  }

  // Ops with the same traceback share a note: this counts tracebacks, not ops.
  if (notes.size() > 1)
    os << "[fused from " << notes.size() << " source locations]";

  return result;
}

LogicalResult FuncOp::emitMojo(EmitMojoState &state) {
  // Emit the fusion info tree as a top-level comment before the function.
  state.file->comment("FusionInfo:");
  std::string fusionTree = getFusionInfoAttr().toPrettyTree();
  for (auto line : llvm::split(fusionTree, '\n'))
    state.file->comment(("  " + line).str());

  // If MOGG, this is an advanced-fusion stub outlined by
  // OutlineRoutines. Otherwise it was a AsyncRoutineOp
  // which has that implicit void** ABI.
  if (getAbi() == ABIKind::MOGG)
    return emitMojoMOGGABI(state);
  return emitMojoMGPABI(state);
}

LogicalResult FuncOp::emitMojoMGPABI(EmitMojoState &state) {
  state.mojoReturnValues.clear();
  state.mojoConstantResources.clear();

  bool errOccurred = false;
  static const MOGG::MojoValue vMutAnyOrigin = MOGG::kComptimeMutAnyOrigin;
  static const MOGG::MojoValue vPointer = MOGG::kStructPointer;
  static const MOGG::MojoValue vOpaquePointer = MOGG::kComptimeOpaquePointer;

  state.file->def(
      getSymNameAttr().strref(), {},
      {MOGG::NamedMojoDef("arg", vPointer[{vOpaquePointer, vMutAnyOrigin}])},
      std::nullopt, /*exported=*/true, /*raises=*/false,
      /*isAlwaysInline=*/false, [&](const MOGG::FunctionBody &functionBody) {
        state.file->comment(
            "This is the entry point of the kernel. The argument is a "
            "pointer to a list of inputs and outputs.");

        auto runtimeArgument = functionBody.arguments.front().resolvedName;
        auto &kernelBody = getBody().front();
        // runtimeArgument order: inputs and DPS outputs, then return values
        // (chain and non-DPS outputs).
        //
        // The runtime expects the generated Mojo to take ownership of every
        // AsyncValue input slot, even if unused:
        //
        //     var val = AnyAsyncValueRef(take_slot=args[i])
        //
        // Non-async arguments (e.g. buffer constants) remain raw pointer slots.
        for (auto argument : kernelBody.getArguments()) {
          MOGG::MojoValue slotPtr =
              runtimeArgument.pointerOffsetGet(argument.getArgNumber());
          if (isa<MOGG::AsyncType>(argument.getType())) {
            MOGG::MojoValue local = state.file->var(
                llvm::formatv("{0}(take_slot={1})",
                              MOGG::kStructAnyAsyncValueRef, slotPtr.text)
                    .str(),
                /*cache=*/false);
            state.setMojoValueFor(argument, local);

            // The unpacked result is an owning handle to the backing AsyncValue
            // and must be kept alive for the duration of the compiled function.
            state.markAsKeepAlive(local);
          } else {
            state.setMojoValueFor(argument, slotPtr);
          }
        }
        // Return values are DPS to the runtime but value-semantic inside the
        // kernel, so they get a mapping for mogg.return and mogg.async.pack.
        uint64_t numArguments = getBodyBlock().getNumArguments();
        for (uint64_t i = 0; i < getNumResults(); ++i) {
          state.mojoReturnValues.emplace_back(
              runtimeArgument.pointerOffsetGet(i + numArguments));
        }

        // Constant resources follow in the void** array as ptr + size pairs.
        for (uint64_t i = 0; i < getConstantResources().size(); ++i) {
          uint64_t flatIndex = i * 2 + numArguments + getNumResults();
          MOGG::MojoValue ptr = runtimeArgument.pointerOffsetGet(flatIndex);
          // The ABI is that the bytecount is directly stored as an
          // OpaquePointer.
          MOGG::MojoValue byteCount = OpaquePointerRef(runtimeArgument)
                                          .bitcast(kStructInt)()
                                          .pointerOffsetGet(flatIndex + 1);
          state.mojoConstantResources.emplace_back(
              std::tuple<MOGG::MojoValue, MOGG::MojoValue>{ptr, byteCount});
        }

        // void** ABI entry-point functions are never `raises`, so we cannot
        // use `with Trace[...]` here (Trace.__enter__ is raises). Tracing
        // is handled in the MOGG ABI function this entry point calls.
        errOccurred = llvm::any_of(getOps(), [&](mlir::Operation &op) {
          return state.lowerOpToMojo(&op).failed();
        });
        if (!errOccurred)
          state.genAllKeepAliveStatements();
      });

  if (errOccurred)
    return failure();
  return success();
}

LogicalResult FuncOp::emitMojoMOGGABI(EmitMojoState &state) {
  // The MOGG-ABI stub takes raw runtime handles (a `!mogg.pointer` per input
  // then output, the dynamic `!mogg.dim`s, a `!mogg.context`) and emits
  // straight-line Mojo, with no async wrapping or `void**` marshalling.

  SmallVector<MOGG::NamedMojoDef> inputTypes;
  for (BlockArgument arg : getBody().getArguments()) {
    MOGG::NamedMojoDef input("arg", state.mlirTypeToMojoType(arg.getType()));
    // A device-graph recording body records through its builder parameter, and
    // `DeviceGraphBuilder`'s recording methods take `mut self`.
    if (isa<MGP::DeviceGraphBuilderType>(arg.getType()))
      input.argConvention = "mut";
    inputTypes.push_back(std::move(input));
  }

  // A shape function hands back its shape.
  // A recording body may hand back several; they cross as one Mojo tuple, which
  // `mogg.call` destructures at the call site.
  MOGG::OutputOp bodyOutput = getBodyTerminator();
  SmallVector<Value> returned(bodyOutput.getOperands());
  std::optional<MOGG::MojoValue> returnType;
  if (returned.size() == 1) {
    returnType = state.mlirTypeToMojoType(returned.front().getType());
  } else if (returned.size() > 1) {
    returnType =
        state.file->tupleType(llvm::map_to_vector(returned, [&](Value value) {
          return state.mlirTypeToMojoType(value.getType());
        }));
  }

  bool errOccurred = false;
  state.file->def(
      getSymNameAttr().str(), /*parameters=*/{}, inputTypes, returnType,
      /*exported=*/false,
      /*raises=*/isThrows(state.moduleSymbolTable),
      /*isAlwaysInline=*/false, [&](const MOGG::FunctionBody &functionBody) {
        for (auto &&[mlirArg, mojoArg] :
             llvm::zip(getBody().getArguments(), functionBody.arguments))
          state.setMojoValueFor(mlirArg, mojoArg.resolvedName);

        errOccurred = llvm::any_of(getOps(), [&](mlir::Operation &op) {
          return state.lowerOpToMojo(&op).failed();
        });
        if (!errOccurred && !returned.empty()) {
          SmallVector<MOGG::MojoValue> values;
          for (Value value : returned)
            values.push_back(state.getMojoValueFor(value));
          state.file->returnsValue(values.size() == 1
                                       ? values.front()
                                       : state.file->tupleLiteral(values));
        }
      });

  return failure(errOccurred);
}

//===----------------------------------------------------------------------===//
// Advanced-fusion codegen op emitters (MOGG ABI)
//===----------------------------------------------------------------------===//

LogicalResult ShapeCreateOp::emitMojo(EmitMojoState &state) {
  // Encode the shape as a `Coord` -- static dims as compile-time `Idx[N]`,
  // dynamic dims as runtime `Scalar[DType.int](<dim>)` sourced from the
  // `!mogg.dim` operands. `tensor.create` builds a row-major `Layout` from it.
  MojoValue coord =
      state.getShapeAsCoordMojoValue(getShape(), getDynamicDims());
  state.setMojoValueFor(getResult(), state.file->var(coord));
  return success();
}

// Records the comptime `StaticTensorSpec` of `tensor`: the layout of its tile
// and `alignment`. A comptime alias in the enclosing scope, so closures and
// functor instantiations can name it.
static void recordTensorSpec(EmitMojoState &state, Value tensor,
                             const MojoValue &dtype,
                             const MojoValue &alignment) {
  MojoValue layout = TileTensorRef(state.getMojoValueFor(tensor)).layoutType();
  MojoValue spec = state.file->comptime(
      kStructStaticTensorSpec[{dtype, layout.get(kParameterRank), layout}](
          {alignment, kStructAddressSpace.get(kEnumAddressSpaceGeneric)}));
  state.setTensorSpecFor(tensor, spec);
}

// Records the spec of a view that keeps the dtype and alignment of the tensor
// it views, whose spec is `inputSpec`.
static void recordViewSpec(EmitMojoState &state, Value view,
                           const MojoValue &inputSpec) {
  recordTensorSpec(state, view, inputSpec.get(kParameterDType),
                   inputSpec.get(kParameterAlignment));
}

// Records the spec of a slice view of the tensor whose spec is `inputSpec`.
// The view keeps the dtype, and its static starts and steps bound its
// alignment.
static void recordSliceViewSpec(EmitMojoState &state, Value view,
                                const MojoValue &inputSpec,
                                const MojoValue &staticStarts,
                                const MojoValue &staticSteps) {
  MojoValue dtype = inputSpec.get(kParameterDType);
  recordTensorSpec(
      state, view, dtype,
      kFnMoggSliceViewAlignment[{dtype, inputSpec.get(kParameterStaticLayout),
                                 staticStarts, staticSteps}](
          {inputSpec.get(kParameterAlignment)}));
}

LogicalResult TensorCreateOp::emitMojo(EmitMojoState &state) {
  ErrorOr<DType> dtypeOr = M::MO::fromMLIRType(getElementType());
  ASSERT_STREAM(!dtypeOr.isError(),
                "Failed to extract dtype from tensor.create element type");
  MojoValue dTypeParam = state.mlirDTypeToMojoType(*dtypeOr);
  // Device kind (cpu vs gpu) is on the op's own `$device` attr, so the
  // preferred alignment is picked locally without reaching out to the stub.
  MojoValue alignmentParam(static_cast<uint64_t>(
      M::Driver::getPreferredAlignment(getDevice().str())));

  // Build a row-major `Layout` from the shape Coord produced by `shape.create`.
  auto layoutVar =
      state.file->var(rowMajorLayout(state.getMojoValueFor(getShape())));

  // Reuse the legacy `mogg.tensor.__init__` primitive: the two ops build the
  // same tensor.
  auto tensorInitPrimDecl =
      state.registry.lookupPrimitive(TensorInitOp::getOperationName());
  ASSERT_STREAM(tensorInitPrimDecl,
                "Primitive not found for " << TensorInitOp::getOperationName());
  MojoValue moggTensorInit(primitiveMojoName(tensorInitPrimDecl));
  state.setMojoValueFor(getTensor(),
                        state.file->var(moggTensorInit[{dTypeParam}](
                            {state.getMojoValueFor(getPtr()), layoutVar})));
  recordTensorSpec(state, getTensor(), dTypeParam, alignmentParam);

  return success();
}

//   var workspace = _MoggWorkspace[type_of(layout)](bytes, layout)
LogicalResult WorkspaceCreateOp::emitMojo(EmitMojoState &state) {
  state.declare(kWorkspaceDefinitions);
  MojoValue layout =
      state.file->var(rowMajorLayout(state.getMojoValueFor(getSize())));
  state.setMojoValueFor(
      getWorkspace(),
      state.file->var(MojoValue("_MoggWorkspace")[{kFnTypeOf({layout})}](
          {state.getMojoValueFor(getPtr()), layout})));
  return success();
}

LogicalResult TensorCreateSliceOp::emitMojo(EmitMojoState &state) {
  // Mojo infers dtype/rank/start_type/stop_type/step_type from the argument
  // types. output_static_shape/static_starts/static_steps carry what is
  // statically known about the view, from this op's attributes.
  auto sliceCreatePrimDecl =
      state.registry.lookupPrimitive(TensorCreateSliceOp::getOperationName());
  ASSERT_STREAM(sliceCreatePrimDecl,
                "Primitive not found for "
                    << TensorCreateSliceOp::getOperationName());
  MojoValue primitive(primitiveMojoName(sliceCreatePrimDecl));
  MojoValue outputStaticShape = state.file->comptime(
      EmitMojoState::getAsCoordMojoValue(getOutShape().getIntDims()));
  MojoValue staticStarts = state.file->comptime(
      EmitMojoState::getAsCoordMojoValue(getStaticStart()));
  MojoValue staticSteps =
      state.file->comptime(EmitMojoState::getAsCoordMojoValue(getStaticStep()));
  MojoValue result = state.file->var(
      primitive[{kParameterOutputStaticShape.equal(outputStaticShape),
                 kParameterStaticStarts.equal(staticStarts),
                 kParameterStaticSteps.equal(staticSteps)}](
          {state.getMojoValueFor(getInput()),
           state.getMojoValueFor(getStarts()),
           state.getMojoValueFor(getStops()),
           state.getMojoValueFor(getSteps())}));
  state.setMojoValueFor(getResult(), result);
  recordSliceViewSpec(state, getResult(), state.getTensorSpecFor(getInput()),
                      staticStarts, staticSteps);
  return success();
}

LogicalResult TensorCreateStaticSliceOp::emitMojo(EmitMojoState &state) {
  // Mojo infers dtype/rank from the input.
  auto primDecl = state.registry.lookupPrimitive(
      TensorCreateStaticSliceOp::getOperationName());
  ASSERT_STREAM(primDecl, "Primitive not found for "
                              << TensorCreateStaticSliceOp::getOperationName());
  MojoValue primitive(primitiveMojoName(primDecl));
  SmallVector<int64_t> starts(getStaticStart());
  SmallVector<int64_t> steps(getStaticStep());
  // A rank-0 view is emitted as rank 1, which it reads from 0 with step 1.
  if (starts.empty()) {
    starts.push_back(0);
    steps.push_back(1);
  }
  MojoValue outputStaticShape = state.file->comptime(
      EmitMojoState::getAsCoordMojoValue(getStaticOutShape().getIntDims()));
  MojoValue staticStarts =
      state.file->comptime(EmitMojoState::getAsCoordMojoValue(starts));
  MojoValue staticSteps =
      state.file->comptime(EmitMojoState::getAsCoordMojoValue(steps));
  MojoValue result = state.file->var(
      primitive[{kParameterOutputStaticShape.equal(outputStaticShape),
                 kParameterStaticStarts.equal(staticStarts),
                 kParameterStaticSteps.equal(staticSteps)}](
          {state.getMojoValueFor(getInput()),
           state.getMojoValueFor(getRuntimeOutShape())}));
  state.setMojoValueFor(getResult(), result);
  recordSliceViewSpec(state, getResult(), state.getTensorSpecFor(getInput()),
                      staticStarts, staticSteps);
  return success();
}

// Prints a view whose layout comes from its output shape at runtime:
//
//   comptime static_shape = Coord(...)                                  (1)
//   var view = <primitive>[output_static_shape = static_shape](
//       <$input>, <$runtimeOutShape>)                                   (2)
//
// Mojo infers dtype/rank from $input. A broadcast reads its strides from the
// input but its runtime dims from `$runtimeOutShape`, which a slice composed on
// top clamps against; a reshape also de-linearizes its strides from it.
template <typename OpT>
static LogicalResult emitShapedView(OpT op, EmitMojoState &state) {
  auto primDecl = state.registry.lookupPrimitive(OpT::getOperationName());
  ASSERT_STREAM(primDecl,
                "Primitive not found for " << OpT::getOperationName());
  MojoValue primitive(primitiveMojoName(primDecl));
  // (1)
  MojoValue outputStaticShape = state.file->comptime(
      EmitMojoState::getAsCoordMojoValue(op.getStaticOutShape().getIntDims()));
  // (2)
  MojoValue result = state.file->var(
      primitive[{kParameterOutputStaticShape.equal(outputStaticShape)}](
          {state.getMojoValueFor(op.getInput()),
           state.getMojoValueFor(op.getRuntimeOutShape())}));
  state.setMojoValueFor(op.getResult(), result);
  recordViewSpec(state, op.getResult(), state.getTensorSpecFor(op.getInput()));
  return success();
}

LogicalResult TensorCreateBroadcastOp::emitMojo(EmitMojoState &state) {
  return emitShapedView(*this, state);
}

LogicalResult TensorCreateReshapeOp::emitMojo(EmitMojoState &state) {
  return emitShapedView(*this, state);
}

LogicalResult IndexReshapeOp::emitMojo(EmitMojoState &state) {
  // Per-index reshape (store side, inside an epilogue functor): remap the
  // `Coord` index to the output shape preserving the row-major offset via
  // `mogg.index.reshape`. The from/to shapes ride as runtime `Coord` args:
  // static dims as `Idx[N]` components, dynamic dims' real values as epilogue
  // shape captures (`$dynamicShapes`), or an all-static `Coord` built here
  // when the shape is static.
  auto primDecl =
      state.registry.lookupPrimitive(IndexReshapeOp::getOperationName());
  ASSERT_STREAM(primDecl, "Primitive not found for "
                              << IndexReshapeOp::getOperationName());
  MojoValue primitive(primitiveMojoName(primDecl));

  // Inside the epilogue functor, `output()` is the functor body being
  // emitted, as for `TensorLoadOp`/`TensorStoreOp`.
  MojoBuilder &builder = *state.file;

  SmallVector<MojoValue> primArgs = {state.getMojoValueFor(getIndex())};
  if (getDynamicShapes().empty()) {
    // A rank-0 shape is emitted as rank-1 extent-1, here as everywhere else,
    // so the ranks must follow: a `to_rank` of 0 contradicts its own shape.
    primArgs.push_back(
        builder.var(state.getShapeAsCoordMojoValue(getFromShape(), {})));
    primArgs.push_back(
        builder.var(state.getShapeAsCoordMojoValue(getToShape(), {})));
  } else {
    // `$dynamicShapes` is [from-shape, to-shape] (see the MAPToMOGG
    // lowering): functor shape-capture fields or kernel-scope `!mogg.shape`
    // Coords, both already `Coord` values.
    primArgs.push_back(state.getMojoValueFor(getDynamicShapes()[0]));
    primArgs.push_back(state.getMojoValueFor(getDynamicShapes()[1]));
  }

  MojoValue newCoord = builder.var(primitive[{MojoValue("to_rank").equal(
      uint64_t(getToShape().getRankNonZero()))}](primArgs));
  state.setMojoValueFor(getResult(), newCoord);
  return success();
}

LogicalResult IndexSliceSelectOp::emitMojo(EmitMojoState &state) {
  // Per index, in kernel scope. As for `IndexReshapeOp` above, the static
  // bounds ride as comptime `Coord` params so the primitive folds every
  // unsliced dim, and the in/out shapes ride as runtime `Coord` args -- the
  // kernel-scope shapes the closure captures, or an all-static `Coord` built
  // here. The body is emitted where the primitive's in-slice bit is set, with
  // its argument bound to the output index.
  auto primDecl =
      state.registry.lookupPrimitive(IndexSliceSelectOp::getOperationName());
  ASSERT_STREAM(primDecl, "Primitive not found for "
                              << IndexSliceSelectOp::getOperationName());
  MojoValue primitive(primitiveMojoName(primDecl));

  MojoBuilder &builder = *state.file;

  SmallVector<MojoValue> args = {state.getMojoValueFor(getIndex())};
  // The shapes are already `Coord` values: kernel-scope `!mogg.shape` Coords
  // the closure captures. A static shape (no captures) is built here.
  if (getDynamicShapes().empty()) {
    args.push_back(
        builder.var(state.getShapeAsCoordMojoValue(getInShape(), {})));
    args.push_back(
        builder.var(state.getShapeAsCoordMojoValue(getOutShape(), {})));
  }
  for (Value shape : getDynamicShapes())
    args.push_back(state.getMojoValueFor(shape));

  auto comptimeTuple = [&](ArrayRef<int64_t> values) {
    return builder.comptime(EmitMojoState::getAsCoordMojoValue(values));
  };
  MojoValue inverse = builder.var(
      primitive[{kParameterStaticStarts.equal(comptimeTuple(getStaticStart())),
                 kParameterStaticSteps.equal(comptimeTuple(getStaticStep()))}](
          args));
  Block &body = getBody().front();
  state.setMojoValueFor(body.getArgument(0), builder.var(inverse[uint64_t(0)]));
  MojoValue inSlice = builder.var(inverse[uint64_t(1)]);

  // The body runs on the false edge of `not in_slice`, the branch sense of an
  // early-return guard. LLVM keeps that sense into the PTX, and with the body
  // on the true edge instead, ptxas spent an extra register and extra moves on
  // the KV-cache window store.
  bool failed = false;
  builder.if_(MojoValue("not " + inSlice.text), [&] { builder.pass(); })
      .else_([&] {
        failed = llvm::any_of(body, [&](Operation &op) {
          return state.lowerOpToMojo(&op).failed();
        });
      });
  return failure(failed);
}

// Input `r`'s extent on the select's axis: the static one as an `Idx`, or the
// runtime one read from the input's shape, a kernel-scope `Coord`.
static MojoValue concatExtent(EmitMojoState &state, IndexConcatSelectOp select,
                              unsigned r) {
  int64_t extent = select.getStaticConcatSizes().getIntDims()[r];
  if (!ShapedType::isDynamic(extent))
    return EmitMojoState::getComptimeIdx(extent);
  Value shape = select.getDynamicShapes()[r];
  return state.getMojoValueFor(shape)[uint64_t(select.getAxis())];
}

LogicalResult IndexConcatSelectOp::emitMojo(EmitMojoState &state) {
  // Emits the regions as one closure, `concat_inputs[input_index](i)`, whose
  // `comptime if` branches each read one input at an index into it, as wide
  // as the enclosing closure's vectors, then hands it to the primitive, which
  // picks the input holding the vector at `$index`, rebases the index and
  // calls the branch. Sharing the width lets a region use values the
  // enclosing closure computed, such as a constant hoisted out of it.
  // A select sits in a foreach's closure or, fused into a reduction, in a
  // phase's or the row tile's. Each enters an `ElementwiseLambdaRegion` with
  // the width used here, and its launch keeps every vector inside one input
  // (the width limit), so a rebased index keeps the vector's alignment.
  auto primDecl =
      state.registry.lookupPrimitive(IndexConcatSelectOp::getOperationName());
  ASSERT_STREAM(primDecl, "Primitive not found for "
                              << IndexConcatSelectOp::getOperationName());
  MojoValue primitive(primitiveMojoName(primDecl));

  ASSERT_STREAM(state.findRegion<ElementwiseLambdaRegion>(),
                "IndexConcatSelectOp::emitMojo reached outside a closure; "
                "a concat select has no functor lowering");
  MojoValue width = state.currentRegion<ElementwiseLambdaRegion>().width();
  MojoBuilder &builder = *state.file;

  ErrorOr<DType> dtypeOr = M::MO::fromMLIRType(
      cast<SimdType>(getResult().getType()).getElementType());
  ASSERT_STREAM(!dtypeOr.isError(), "the verifier requires a !mogg.simd");
  MojoValue dtype = state.mlirDTypeToMojoType(*dtypeOr);

  MojoValue simdType = MojoValue(kStructSIMD)[{dtype, width}];
  bool failed = false;
  MojoValue closure = builder.lambda(
      "concat_inputs", {NamedMojoDef::asVerbatim("input_index", kStructInt)},
      {NamedMojoDef::asVerbatim("i", kStructCoord)},
      /*returnType=*/simdType, MojoBuilder::LambdaInline::kAlways,
      /*raises=*/false,
      /*captureConvention=*/"var", [&](const FunctionBody &fb) {
        auto emitRegion = [&](Region &region) {
          return [&, regionPtr = &region] {
            Block &block = regionPtr->front();
            state.setMojoValueFor(block.getArgument(0),
                                  fb.arguments[0].resolvedName);
            for (Operation &op : block.without_terminator())
              if (state.lowerOpToMojo(&op).failed())
                failed = true;
            auto yield = cast<YieldOp>(block.getTerminator());
            builder.returnsValue(
                state.getMojoValueFor(yield.getOperand(0)).rebind(simdType));
          };
        };
        MutableArrayRef<Region> regions = getInputs();
        auto isRegion = [&](size_t r) {
          return fb.parameters[0].resolvedName.eq(MojoValue(uint64_t(r)));
        };
        if (regions.size() == 1) {
          emitRegion(regions[0])();
          return;
        }
        MojoBuilder &chain =
            builder.if_(isRegion(0), emitRegion(regions[0]), /*comptime=*/true);
        for (size_t r = 1; r + 1 < regions.size(); ++r)
          (void)chain.elif_(isRegion(r), emitRegion(regions[r]));
        chain.else_(emitRegion(regions.back()));
      });
  if (failed)
    return failure();

  // Every input's extent: the primitive picks the input from all but the
  // last's, and checks a debug build's reads against each. The runtime ones
  // are read only where a static one is unknown.
  SmallVector<MojoValue> extents;
  for (unsigned r = 0, e = getInputs().size(); r < e; ++r)
    extents.push_back(concatExtent(state, *this, r));
  MojoValue sizes = builder.var(kStructCoord(extents));

  MojoValue result = builder.var(primitive[{
      MojoValue("dtype").equal(dtype), MojoValue("width").equal(width),
      MojoValue("axis").equal(MojoValue(uint64_t(getAxis())))}](
      {state.getMojoValueFor(getIndex()), closure, sizes}));
  state.setMojoValueFor(getResult(), result);
  return success();
}

LogicalResult TensorCreateTransposeOp::emitMojo(EmitMojoState &state) {
  // Mojo infers dtype/rank/perm_type from $input/$perm.
  // output_static_shape/static_permutations carry the compile-time-known parts
  // (`?` where runtime-only); the runtime `$perm` supplies the rest, and a
  // fully static perm has none.
  auto transposeCreatePrimDecl = state.registry.lookupPrimitive(
      TensorCreateTransposeOp::getOperationName());
  ASSERT_STREAM(transposeCreatePrimDecl,
                "Primitive not found for "
                    << TensorCreateTransposeOp::getOperationName());
  MojoValue primitive(primitiveMojoName(transposeCreatePrimDecl));
  MojoValue outputStaticShape = state.file->comptime(
      EmitMojoState::getAsCoordMojoValue(getOutShape().getIntDims()));
  MojoValue staticPermutations = state.file->comptime(
      EmitMojoState::getAsCoordMojoValue(getStaticPermutations()));
  SmallVector<MojoValue> args = {state.getMojoValueFor(getInput())};
  if (Value permutations = getPermutations())
    args.push_back(state.getMojoValueFor(permutations));
  MojoValue result = state.file->var(
      primitive[{kParameterOutputStaticShape.equal(outputStaticShape),
                 kParameterStaticPermutations.equal(staticPermutations)}](
          args));
  state.setMojoValueFor(getResult(), result);
  recordViewSpec(state, getResult(), state.getTensorSpecFor(getInput()));
  return success();
}

LogicalResult TensorCreateCollapseOp::emitMojo(EmitMojoState &state) {
  auto primDecl = state.registry.lookupPrimitive(
      TensorCreateCollapseOp::getOperationName());
  ASSERT_STREAM(primDecl, "Primitive not found for "
                              << TensorCreateCollapseOp::getOperationName());
  MojoValue primitive(primitiveMojoName(primDecl));
  MojoValue outputStaticShape = state.file->comptime(
      EmitMojoState::getAsCoordMojoValue(getOutShape().getIntDims()));
  MojoValue groups =
      state.file->comptime(EmitMojoState::getAsCoordMojoValue(getGroups()));
  // The rank as a literal: Mojo can't fold a rank read off
  // `output_static_shape` when it unifies it with the rank a kernel's other
  // tensors bind.
  MojoValue result = state.file->var(primitive[{
      kParameterOutputStaticShape.equal(outputStaticShape),
      MojoValue("groups").equal(groups),
      MojoValue("out_rank")
          .equal(MojoValue(std::to_string(getOutShape().getRank())))}](
      {state.getMojoValueFor(getInput())}));
  state.setMojoValueFor(getResult(), result);
  recordViewSpec(state, getResult(), state.getTensorSpecFor(getInput()));
  return success();
}
namespace {} // namespace

// Checks a declarative call and infers the parameters of both entry points.
// It emits nothing itself: its callees emit
//
//   Kernel[...].execute_configuration[...](operand0, operand1, ...)
//   Kernel[...].execute_device[...](operand0, operand1, ...)
static FailureOr<DeclarativeCall>
prepareDeclarativeCall(Operation *op, EmitMojoState &state, ValueRange outputs,
                       ValueRange inputs, KernelDeclAdaptor &adaptor,
                       DictionaryAttr kernelParams) {
  DeclarativeCall call;
  SmallVector<Value> operandValues(outputs.begin(), outputs.end());
  llvm::append_range(operandValues, inputs);
  for (Value value : operandValues) {
    if (!isa<MOGG::TensorType, MOGG::BufferType, MOGG::ScalarType,
             MOGG::WorkspaceType>(value.getType())) {
      op->emitOpError() << "a declarative launch passes only tensors, buffers, "
                           "scalars, and a workspace to the device, but got "
                        << value.getType();
      return failure();
    }
    if (isa<MOGG::ScalarType>(value.getType())) {
      call.kinds.push_back(DeviceArgKind::Scalar);
      continue;
    }
    // A fused operand against a trait bound carries the contract that makes
    // its create op build a device-passable trait tensor.
    Operation *def = value.getDefiningOp();
    bool traitFused = false;
    if (auto epilogue = dyn_cast_or_null<TensorCreateEpilogueOp>(def))
      traitFused = static_cast<bool>(epilogue.getContract());
    else if (auto prologue = dyn_cast_or_null<TensorCreatePrologueOp>(def))
      traitFused = static_cast<bool>(prologue.getContract());
    if (traitFused) {
      call.kinds.push_back(DeviceArgKind::Fused);
      continue;
    }
    if (isa_and_nonnull<TensorCreateEpilogueOp, TensorCreatePrologueOp,
                        TileCreateEpilogueOp>(def)) {
      op->emitOpError("a declarative launch passes a fused tensor only to a "
                      "trait-bound operand");
      return failure();
    }
    call.kinds.push_back(DeviceArgKind::Tile);
  }
  call.operands = llvm::map_to_vector(
      operandValues, [&](Value value) { return state.getMojoValueFor(value); });
  call.values = std::move(operandValues);

  FailureOr<KernelCallee> executeConfiguration = resolveKernelCallee(
      op, state, adaptor, KernelFunctionKind::ExecuteConfiguration,
      kernelParams);
  FailureOr<KernelCallee> executeDevice = resolveKernelCallee(
      op, state, adaptor, KernelFunctionKind::ExecuteDevice, kernelParams);
  if (failed(executeConfiguration) || failed(executeDevice))
    return failure();
  call.executeConfiguration = std::move(*executeConfiguration);
  call.executeDevice = std::move(*executeDevice);
  return call;
}

// Emits a wrapper for `execute_device` (named `execute_device_N` below). The
// launch passes each operand the host built, and encodes it as its device type.
// A tensor's device type is its `TileTensor` projection, which carries no
// `Input`/`Output` role, so the wrapper rebuilds the operand from it and
// `execute_device` sees the operand types and roles the host built. A fused
// tensor has no single buffer to project: it holds a fusion functor over the
// tensors it captures. Its device type is the access-enabled view on which the
// fusion runs, which `execute_device` takes as is. `body` emits the kernel's
// statements:
//
//   def execute_device_N(a0: T0.device_type, a1: T1, a2: T2.device_type):
//       Kernel[...].execute_device[...](T0(a0), a1, a2)
static MojoValue
emitDeviceKernel(MojoBuilder &builder, ArrayRef<NamedMojoDef> arguments,
                 std::function<void(const FunctionBody &)> &&body) {
  return builder.lambda("execute_device_", /*parameters=*/{}, arguments,
                        /*returnType=*/std::nullopt,
                        MojoBuilder::LambdaInline::kAutomatic,
                        /*raises=*/false,
                        /*captureConvention=*/"", std::move(body));
}

// Emits the launch of `kernel` on `ctx`. `mogg_launch_declarative` compiles
// it and enqueues it with `config`'s grid and block dims:
//
//   mogg_launch_declarative[execute_device_N](ctx, config, operand0, operand1)
static void emitLaunch(EmitMojoState &state, const MojoValue &ctx,
                       const MojoValue &kernel, ArrayRef<MojoValue> kernelArgs,
                       const MojoValue &config) {
  SmallVector<MojoValue> launchArgs{ctx, config};
  llvm::append_range(launchArgs, kernelArgs);
  state.file->call(kFnMoggLaunchDeclarative, {kernel}, launchArgs);
  state.genAllKeepAliveStatements();
}

// Emits the launch of a declarative kernel. `execute_configuration` returns a
// `GridBlockExecutionConfig`, which provides the launch's grid and block dims:
//
//   var config = Kernel[...].execute_configuration[...](operands...)
//   comptime T0 = type_of(operand0)  # one per operand
//   def execute_device_N(a0: T0.device_type, a1: T1, ...):
//       Kernel[...].execute_device[...](T0(a0), a1, ...)
//   mogg_launch_declarative[execute_device_N](ctx, config, operand0,
//                                             operand1, ...)
static LogicalResult emitDeclarativeLaunch(CallOpaqueOp op,
                                           EmitMojoState &state,
                                           KernelDeclAdaptor &adaptor) {
  if (op.getDeviceContexts().size() != 1)
    return op.emitOpError("a declarative launch takes one device context");
  FailureOr<DeclarativeCall> call =
      prepareDeclarativeCall(op, state, op.getOutputs(), op.getInputs(),
                             adaptor, op.getKernelParamAttr());
  if (failed(call))
    return failure();

  MojoBuilder &builder = *state.file;
  MojoValue ctx = state.getMojoValueFor(op.getDeviceContexts().front());
  // Only `execute_device` takes the workspace.
  ArrayRef<MojoValue> configOperands =
      adaptor.executeDeviceFunction->dropWorkspaceInput(
          ArrayRef<MojoValue>(call->operands));
  MojoValue config =
      builder.var(call->executeConfiguration(configOperands), /*cache=*/false);
  DeviceKernelArgs args;
  SmallVector<unsigned> indices = args.add(builder, *call);
  MojoValue kernel =
      emitDeviceKernel(builder, args.parameters, [&](const FunctionBody &body) {
        builder.call(call->executeDevice.function,
                     call->executeDevice.parameters,
                     args.rebuild(body, indices));
      });
  emitLaunch(state, ctx, kernel, args.launchArgs, config);
  return success();
}

// Emits a call to the kernel's `execute`, which launches the kernel itself:
//
//   Kernel[...].execute[...](output0, input0, ctx)
static LogicalResult emitExecuteCall(CallOpaqueOp op, EmitMojoState &state,
                                     KernelDeclAdaptor &adaptor) {
  // DPS: outputs, then inputs, then `$device_contexts` (wired by `MAPToMOGG`)
  // to match the execute signature's trailing `ctx`. For a distributed kernel
  // `ConformCallOperands` packed it into one tuple that emits as a
  // `DeviceContextArray`.
  SmallVector<MojoValue> operands;
  for (Value out : op.getOutputs())
    operands.push_back(state.getMojoValueFor(out));
  for (Value in : op.getInputs())
    operands.push_back(state.getMojoValueFor(in));
  for (Value ctx : op.getDeviceContexts())
    operands.push_back(state.getMojoValueFor(ctx));

  FailureOr<KernelCallee> execute = resolveKernelCallee(
      op, state, adaptor, KernelFunctionKind::Execute, op.getKernelParamAttr());
  if (failed(execute))
    return failure();

  state.file->call(execute->function, execute->parameters, operands);
  state.genAllKeepAliveStatements();
  return success();
}

LogicalResult CallOpaqueOp::emitMojo(EmitMojoState &state) {
  KernelDeclAdaptor adaptor(state.registry.lookupKernelBySymName(getCallee()));
  // A call lowers one of two ways. A declarative kernel gets the launch the
  // graph compiler writes; any other kernel is a call to its `execute`, which
  // launches it itself. Both resolve their callees through
  // `resolveKernelCallee`, so they infer parameters the same way, and each owns
  // the keep-alives that must follow its launch. In a graph blob,
  // `mogg.call.execute_device` calls a declarative kernel instead.
  if (adaptor.isDeclarative())
    return emitDeclarativeLaunch(*this, state, adaptor);
  return emitExecuteCall(*this, state, adaptor);
}

// Returns a declarative call's operands in the order its entry points take
// them: the outputs, then the inputs.
static SmallVector<MojoValue> declarativeOperands(EmitMojoState &state,
                                                  ValueRange outputs,
                                                  ValueRange inputs) {
  SmallVector<MojoValue> operands;
  for (ValueRange values : {outputs, inputs})
    for (Value value : values)
      operands.push_back(state.getMojoValueFor(value));
  return operands;
}

// The call is in a launch's kernel, with operands it built there in their
// roles:
//
//   Kernel[...].execute_device[...](output0, input0, ...)
LogicalResult CallExecuteDeviceOp::emitMojo(EmitMojoState &state) {
  KernelDeclAdaptor adaptor(state.registry.lookupKernelBySymName(getCallee()));
  FailureOr<KernelCallee> executeDevice = resolveKernelCallee(
      *this, state, adaptor, KernelFunctionKind::ExecuteDevice,
      getKernelParamAttr());
  if (failed(executeDevice))
    return failure();
  state.file->call(executeDevice->function, executeDevice->parameters,
                   declarativeOperands(state, getOutputs(), getInputs()));
  return success();
}

//   var config = Kernel[...].execute_configuration[...](output0, input0, ...)
LogicalResult CallExecuteConfigurationOp::emitMojo(EmitMojoState &state) {
  KernelDeclAdaptor adaptor(state.registry.lookupKernelBySymName(getCallee()));
  FailureOr<KernelCallee> executeConfiguration = resolveKernelCallee(
      *this, state, adaptor, KernelFunctionKind::ExecuteConfiguration,
      getKernelParamAttr());
  if (failed(executeConfiguration))
    return failure();
  MojoValue config =
      state.file->var((*executeConfiguration)(declarativeOperands(
                          state, getOutputs(), getInputs())),
                      /*cache=*/false);
  state.setMojoValueFor(getConfig(), config);
  return success();
}

//   var launch = _graph_blob_launch_config(ctx)
LogicalResult GraphBlobLaunchConfigOp::emitMojo(EmitMojoState &state) {
  MojoValue launchConfig(
      primitiveMojoName(state.registry.lookupPrimitive(getOperationName())));
  MojoValue launch =
      state.file->var(launchConfig({state.getMojoValueFor(getDeviceContext())}),
                      /*cache=*/false);
  state.setMojoValueFor(getConfig(), launch);
  return success();
}

//   var active = _graph_blob_active_threads(
//       config.get_grid_dim(), config.get_block_dim(),
//       launch.get_grid_dim(), launch.get_block_dim())
LogicalResult GraphBlobActiveThreadsOp::emitMojo(EmitMojoState &state) {
  MojoValue activeThreads(
      primitiveMojoName(state.registry.lookupPrimitive(getOperationName())));
  MojoValue config = state.getMojoValueFor(getConfig());
  MojoValue launch = state.getMojoValueFor(getLaunch());
  MojoValue active = state.file->var(
      activeThreads(
          {config.get("get_grid_dim")(), config.get("get_block_dim")(),
           launch.get("get_grid_dim")(), launch.get("get_block_dim")()}),
      /*cache=*/false);
  state.setMojoValueFor(getActive(), active);
  return success();
}

// Emits the region as one kernel and launches it with the operands. A dim
// crosses as `Int64`, because GPU launches reject `Int` arguments:
//
//   comptime T0 = type_of(operand0)  # one per operand that isn't a dim
//   def execute_device_N(a0: T0.device_type, a1: Int64, ...):
//       ...  # the region, which reads a1 as Int(a1)
//   mogg_launch_declarative[execute_device_N](ctx, config, operand0,
//                                             Int64(dim1), ...)
LogicalResult GraphBlobLaunchOp::emitMojo(EmitMojoState &state) {
  MojoBuilder &builder = *state.file;
  SmallVector<NamedMojoDef> kernelParams;
  SmallVector<MojoValue> kernelArgs;
  for (Value arg : getArgs()) {
    MojoValue value = state.getMojoValueFor(arg);
    if (isa<DimType>(arg.getType())) {
      kernelParams.emplace_back("operand", kStructInt64);
      kernelArgs.push_back(kStructInt64({value}));
      continue;
    }
    kernelParams.emplace_back(
        "operand", builder.comptime(kFnTypeOf({value})).get("device_type"));
    kernelArgs.push_back(value);
  }

  bool failedToLower = false;
  MojoValue kernel =
      emitDeviceKernel(builder, kernelParams, [&](const FunctionBody &body) {
        EmitMojoState::ValueScope scope(state);
        for (auto [blockArg, param] :
             llvm::zip_equal(getBody().getArguments(), body.arguments))
          state.setMojoValueFor(blockArg, isa<DimType>(blockArg.getType())
                                              ? kStructInt({param.resolvedName})
                                              : param.resolvedName);
        for (Operation &op : getBody().getOps())
          if (failed(state.lowerOpToMojo(&op))) {
            failedToLower = true;
            return;
          }
      });
  if (failedToLower)
    return failure();
  emitLaunch(state, state.getMojoValueFor(getDeviceContext()), kernel,
             kernelArgs, state.getMojoValueFor(getConfig()));
  return success();
}

//   if _graph_blob_is_thread_active(active):
//       ...  # the region
LogicalResult GraphBlobCallOp::emitMojo(EmitMojoState &state) {
  PrimitiveDeclOp isThreadActive =
      state.registry.lookupPrimitive(kMoggGraphBlobIsThreadActiveRegistration);
  MojoValue isActive = MojoValue(primitiveMojoName(isThreadActive))(
      {state.getMojoValueFor(getActive())});
  bool failedToLower = false;
  state.file->if_(isActive, [&] {
    for (Operation &op : getBody().getOps())
      if (failed(state.lowerOpToMojo(&op))) {
        failedToLower = true;
        return;
      }
  });
  return failure(failedToLower);
}

//   _graph_blob_barrier()
LogicalResult GraphBlobBarrierOp::emitMojo(EmitMojoState &state) {
  state.file->call(MojoValue(
      primitiveMojoName(state.registry.lookupPrimitive(getOperationName()))));
  return success();
}

LogicalResult ScalarCreateOp::emitMojo(EmitMojoState &state) {
  const MojoValue &input = state.getMojoValueFor(getTensor());
  // Reuse the `mogg.as_scalar` primitive: both pack a single-element
  // tensor operand into the scalar the kernel expects.
  static constexpr llvm::StringLiteral kAsScalarPrimitive = "mogg.as_scalar";
  auto asScalarPrimDecl = state.registry.lookupPrimitive(kAsScalarPrimitive);
  ASSERT_STREAM(asScalarPrimDecl,
                "Primitive not found for " << kAsScalarPrimitive);
  MojoValue moggAsScalar(primitiveMojoName(asScalarPrimDecl));
  MojoValue scalarValue = moggAsScalar({input});
  state.setMojoValueFor(getScalar(), state.file->var(scalarValue));
  return success();
}
LogicalResult TupleCreateOp::emitMojo(EmitMojoState &state) {
  SmallVector<MojoValue> inputValues = state.getMojoValuesFor(getElements());

  // A `TensorTuple`'s elements are already trait arguments; the tuple holds
  // them by value.
  if (getVariadicAbi() == VariadicABI::TensorTuple) {
    SmallVector<MojoValue> params;
    for (const MojoValue &val : inputValues)
      params.push_back(kFnTypeOf({val}));
    state.setMojoValueFor(
        getTuple(), state.file->var(kStructTensorTuple[params](inputValues)));
    return success();
  }

  // Contexts pack into a `DeviceContextArray[N, _]` instead, via its variadic
  // constructor -- the per-device contexts of a distributed kernel. The `_`
  // infers the `target` parameter from the first context so contexts with a
  // non-default target are accepted. Each stub context is generic over its own
  // `target`, so the rest are rebound to the first's type for the variadic
  // constructor to unify them. Mirrors the `AsTupleOp::emitMojo` context
  // branch.
  if (isa<MOGG::ContextType>(getElements().front().getType())) {
    MojoValue deviceContextArrayConstructor =
        kStructDeviceContextArray[{inputValues.size(), "_"}];
    MojoValue firstContextType = kFnTypeOf({inputValues.front()});
    SmallVector<MojoValue> contexts = {inputValues.front()};
    for (const MojoValue &ctx : llvm::drop_begin(inputValues))
      contexts.push_back(ctx.rebind(firstContextType));
    state.setMojoValueFor(
        getTuple(), state.file->var(deviceContextArrayConstructor(contexts)));
    return success();
  }

  return emitOpError("expected a TensorTuple of trait arguments or a run of "
                     "device contexts");
}

// Loads `width` elements of `arg` at `coord`, a `Coord`.
static MojoValue simdLoadFromCapture(const FusedTensorArg &arg,
                                     const MojoValue &width,
                                     const MojoValue &alignment,
                                     const MojoValue &coord) {
  return kFnSimdLoadFromTile[{kParameterAlignment.equal(arg.alignment),
                              kParameterSimdWidth.equal(width),
                              kParameterElementAlignment.equal(alignment)}](
      {arg.tile, coord});
}

LogicalResult TensorLoadOp::emitMojo(EmitMojoState &state) {
  // The enclosing lambda installs its width and alignment, so they are read
  // from the state rather than assumed. Every fusion lane records its
  // receiver's tile and static alignment via `setFusedTensorArgFor`.
  const FusedTensorArg &arg = state.getFusedTensorArgFor(getTensor());
  const MojoValue &idx = state.getMojoValueFor(getIndex());
  const ElementwiseLambdaRegion &parameters =
      state.currentRegion<ElementwiseLambdaRegion>();
  MojoValue loaded = state.file->var(simdLoadFromCapture(
      arg, parameters.width(), parameters.alignment(), idx));
  state.setMojoValueFor(getResult(), loaded);
  return success();
}

LogicalResult TensorStoreOp::emitMojo(EmitMojoState &state) {
  // Reached from `TensorCreateEpilogueOp`'s `__call__` and from
  // `CallForeachOp`'s closure, whose comptime parameter lists differ: the
  // enclosing lambda installs the width and alignment it runs at.
  const FusedTensorArg &arg = state.getFusedTensorArgFor(getTensor());
  const MojoValue &idx = state.getMojoValueFor(getIndex());
  const MojoValue &value = state.getMojoValueFor(getValue());
  const ElementwiseLambdaRegion &parameters =
      state.currentRegion<ElementwiseLambdaRegion>();

  // The method's generic `dtype` comptime parameter isn't statically known to
  // equal the store target's own dtype, so the stored value needs an explicit
  // rebind to the tile's dtype.
  MojoValue rebound = value.rebind(kStructSIMD[{
      kFnTypeOf({arg.tile}).get(kParameterDType), parameters.width()}]);
  state.file->call(kFnSimdStoreIntoTile,
                   {kParameterAlignment.equal(arg.alignment),
                    kParameterElementAlignment.equal(parameters.alignment())},
                   {arg.tile, idx, rebound});
  return success();
}

// Tile ops have no standalone Mojo form: the tile fusion container that holds
// them emits its body as a whole.
LogicalResult TileLoadOp::emitMojo(EmitMojoState &) {
  return emitOpError("is only emitted by its tile fusion container");
}

LogicalResult TileStoreOp::emitMojo(EmitMojoState &) {
  return emitOpError("is only emitted by its tile fusion container");
}

/// One fused-region functor capture, as the enclosing function sees it.
/// `!mogg.tensor` is opaque, so shape / dtype / mutability are read from the
/// op that creates the capture, as in `CallForeachOp::emitMojo`.
struct FusedCaptureInfo {
  /// The capture's `TileTensor`, an enclosing-function local, and `spec`, its
  /// comptime `StaticTensorSpec`, which carries the static alignment.
  MojoValue tile;
  MojoValue spec;
  /// Literals, baked directly into the functor's field/param types.
  MojoValue dtype;
  MojoValue mut;
};

/// Collects per-capture metadata for a fused-region functor. Baking dtype/mut
/// as literals rather than struct params keeps capture loads statically typed
/// in the method body, so no rebind is needed per load site.
static FailureOr<SmallVector<FusedCaptureInfo>>
collectFusedCaptureInfos(EmitMojoState &state, Operation *op,
                         ValueRange captures) {
  SmallVector<FusedCaptureInfo> infos;
  for (Value cap : captures) {
    // Element type / mutability come from the producing `mogg.tensor.create*`
    // op; everything else from the capture's emitted Mojo value.
    auto create = cap.getDefiningOp<TensorCreateInterface>();
    if (!create)
      return op->emitOpError(
          "capture must be a mogg.tensor.create(.slice|.broadcast|"
          ".transpose|.reshape) result");
    ErrorOr<DType> capDtypeOr = M::MO::fromMLIRType(create.getElementType());
    if (capDtypeOr.isError())
      return op->emitOpError("failed to convert capture dtype to Mojo");

    // Views have already folded their access pattern into the tile's layout.
    infos.push_back({state.getMojoValueFor(cap), state.getTensorSpecFor(cap),
                     state.mlirDTypeToMojoType(*capDtypeOr), create.getMut()});
  }
  return infos;
}

// Builds a tensor over `bytes` with `layout` and `dtype`, via the
// `mogg.tensor.__init__` primitive.
static MojoValue emitBaseTensorFromBytes(EmitMojoState &state, MojoValue dtype,
                                         MojoValue layout, MojoValue bytes) {
  auto tensorInitPrimDecl =
      state.registry.lookupPrimitive(TensorInitOp::getOperationName());
  ASSERT_STREAM(tensorInitPrimDecl,
                "Primitive not found for " << TensorInitOp::getOperationName());
  return state.file->var(MojoValue(primitiveMojoName(
      tensorInitPrimDecl))[{dtype}]({std::move(bytes), layout}));
}

LogicalResult TensorGetPtrOp::emitMojo(EmitMojoState &state) {
  // This op lives in the kernel body (outside any fusion lambda), so
  // `state.file->` is the right scope.
  state.setMojoValueFor(getResult(),
                        state.file->var(kFnMoggTensorBytes(
                            {state.getMojoValueFor(getTensor())})));
  return success();
}

/// The rank a fused-region op's `$shape` operand describes, recovered from the
/// feeding `shape.create` (the opaque `!mogg.shape` handle carries none).
static FailureOr<unsigned> fusedRegionRank(Operation *op, Value shape) {
  auto shapeCreate = shape.getDefiningOp<ShapeCreateOp>();
  if (!shapeCreate)
    return op->emitOpError("shape operand must come from a mogg.shape.create");
  unsigned rank = shapeCreate.getShape().getRank();
  return rank == 0 ? 1 : rank;
}

/// The `Coord` type a fused-region op's `$shape` operand has, spelled from
/// the feeding `shape.create`'s static/dynamic split: static dims as
/// `layout.ComptimeInt[n]`, dynamic ones as `Int`. The functor's shape-
/// capture fields carry it so the reshape primitive the body calls sees the
/// split in the field's own type.
static FailureOr<MojoValue> fusedRegionShapeCoordType(Operation *op,
                                                      Value shape) {
  auto shapeCreate = shape.getDefiningOp<ShapeCreateOp>();
  if (!shapeCreate)
    return op->emitOpError("shape operand must come from a mogg.shape.create");
  SmallVector<MojoValue> elementTypes;
  for (TypedAttr dim : shapeCreate.getShape().getValues()) {
    if (auto staticDim = MOSH::ShapeAttr::getStaticDim(dim))
      elementTypes.push_back(
          MojoValue("layout.ComptimeInt")[MojoValue(*staticDim)]);
    else
      elementTypes.push_back(kStructInt);
  }
  // Rank-0 shapes are represented as rank-1 extent-1, as everywhere else.
  if (elementTypes.empty())
    elementTypes.push_back(MojoValue("layout.ComptimeInt")[int64_t(1)]);
  return kStructCoord[ArrayRef<MojoValue>(elementTypes)];
}
namespace {

/// One MOGG-ABI fusion-lambda flavor. The load side (`map.iter.prologue`) and
/// the store side (`map.iter.epilogue`) differ only in the trait, the method,
/// and whether it returns a value. Mirrors `emitFusionStruct`'s trait/method
/// selection.
struct FusionLambdaInfo {
  /// Prefix for `getIdentifier`, which mints a unique struct name from it
  /// (`EpilogueStoreFunctor_6`).
  llvm::StringRef structName;
  MojoValue traitName;
  MojoValue methodName;
  /// The store lane is handed the kernel's value; the load lane manufactures
  /// one.
  bool takesValue = false;
};
} // namespace

/// Declares the fusion functor for `region` and returns an instance of it.
/// `captureInfos` is filled in with the functor-side field names as the struct
/// is minted. `valueDtype` is the dtype the incoming `value` is rebound to,
/// and is unused by a lane that takes no value.
static FailureOr<MojoValue>
emitMapFusionFunctor(EmitMojoState &state, Region &region,
                     SmallVectorImpl<FusedCaptureInfo> &captureInfos,
                     const FusionLambdaInfo &lane, MojoValue valueDtype,
                     ArrayRef<MojoValue> shapeCaptureTypes = {},
                     ArrayRef<MojoValue> shapeCaptureArgs = {}) {
  unsigned numCaptures = captureInfos.size();
  unsigned numShapeCaptures = shapeCaptureTypes.size();
  MojoValue structNameVal = state.file.declarations().newVar(
      state.file.declarations().getIdentifier(lane.structName.str()));
  // One comptime `StaticTensorSpec` param per capture with a concrete dtype
  // but inferred rank/layout (`_`: a view's symbolic rank wouldn't unify with
  // a literal). It types the capture's tile field and carries its alignment.
  // Read back as `sb.parameters[j]`.
  SmallVector<NamedMojoDef> structParams;
  for (unsigned j = 0; j < numCaptures; ++j)
    structParams.push_back(NamedMojoDef(
        "spec", llvm::formatv("{0}[{1}, _, ...]", kStructStaticTensorSpec,
                              captureInfos[j].dtype.text)
                    .str()));

  // Shape captures (dynamic reshape/slice runtime shapes) become trailing
  // `Coord` fields, typed by each capture's static/dynamic split.
  SmallVector<MojoValue> shapeCaptureFields(numShapeCaptures);

  // Functor-side names per capture: the tile field and the `Self.`-qualified
  // spec param, minted in the struct callback below and read back in the
  // method body.
  SmallVector<MojoValue> selfTileFields(numCaptures);
  SmallVector<MojoValue> selfSpecParams(numCaptures);

  bool errOccurred = false;
  {
    auto declarations = state.file.enterDeclarations();
    state.file.declarations().structDecl(
        structNameVal, structParams,
        {lane.traitName, "ImplicitlyCopyable", "RegisterPassable"},
        [&](const MojoBuilder::StructBody &sb) {
          for (unsigned j = 0; j < numCaptures; ++j) {
            FusedCaptureInfo &capture = captureInfos[j];
            selfSpecParams[j] = MojoValue("Self").get(sb.parameters[j]);
            selfTileFields[j] = state.file.declarations().varDecl(
                TileTensorRef::captureFieldType(capture.dtype.text,
                                                selfSpecParams[j].text));
          }
          for (unsigned k = 0; k < numShapeCaptures; ++k)
            shapeCaptureFields[k] =
                state.file.declarations().varDecl(shapeCaptureTypes[k]);

          // The method must match the conformed trait. Parameters match
          // positionally; names follow the trait for readability.
          //
          // A `mogg.yield`-terminated body returns that value; a store-lane
          // body returns nothing. Read it off the region so it can't disagree
          // with the lane.
          bool returnsValue = isa<YieldOp>(region.front().back());
          MojoValue simdType =
              kStructSIMD[{kParameterDType, kParameterSimdWidth}];
          SmallVector<NamedMojoDef> methodParameters = {
              NamedMojoDef::asVerbatim(kParameterDType, kStructDType),
              NamedMojoDef::asVerbatim(kParameterRank, kStructInt),
              NamedMojoDef::asVerbatim(kParameterSimdWidth, kStructInt),
              NamedMojoDef::asVerbatim(kParameterElementAlignment, kStructInt,
                                       1),
          };
          SmallVector<NamedMojoDef> methodArgs = {
              NamedMojoDef::asVerbatim(kParameterSelf),
              NamedMojoDef::asVerbatim(kParameterIdx, kStructCoord),
          };
          if (lane.takesValue)
            methodArgs.push_back(NamedMojoDef::asVerbatim("value", simdType));

          state.file.declarations().def(
              lane.methodName, methodParameters, methodArgs,
              returnsValue ? std::optional<MojoValue>(simdType)
                           : std::optional<MojoValue>{},
              /*exported=*/false, /*raises=*/false,
              /*isAlwaysInline=*/true, [&](const FunctionBody &functionBody) {
                auto parametersScope =
                    state.enterRegion<ElementwiseLambdaRegion>(
                        /*width=*/functionBody.parameter(kParameterSimdWidth),
                        /*alignment=*/functionBody.parameter(
                            kParameterElementAlignment));

                MojoValue coordIdx = functionBody.arguments[1].resolvedName;

                // The store lanes' body leads with [value, index]; the load
                // lane's leads with [index] alone. Captures follow either way.
                unsigned captureBase = 1;
                if (lane.takesValue) {
                  // `value` is `SIMD[dtype, width]` with the method's generic
                  // `dtype`; nested elementwise calls hardcode `valueDtype`'s
                  // literal, so rebind `value` to it.
                  MojoValue reboundVal = state.file.declarations().var(
                      functionBody.arguments[2].resolvedName.rebind(
                          kStructSIMD[{valueDtype, functionBody.parameter(
                                                       kParameterSimdWidth)}]));
                  state.setMojoValueFor(region.getArgument(0), reboundVal);
                  state.setMojoValueFor(region.getArgument(1), coordIdx);
                  captureBase = 2;
                } else {
                  state.setMojoValueFor(region.getArgument(0), coordIdx);
                }

                for (unsigned j = 0; j < numCaptures; ++j) {
                  // Each capture's block arg reads its tile field; the spec
                  // carries the static alignment.
                  state.setFusedTensorArgFor(
                      region.getArgument(captureBase + j),
                      {kParameterSelf.get(selfTileFields[j]),
                       selfSpecParams[j].get(kParameterAlignment)});
                }

                // Shape captures follow the tensor captures as trailing block
                // args; each resolves straight to its own `Coord` field.
                for (unsigned k = 0; k < numShapeCaptures; ++k)
                  state.setMojoValueFor(
                      region.getArgument(captureBase + numCaptures + k),
                      kParameterSelf.get(shapeCaptureFields[k]));

                Block &body = region.front();
                // A `mogg.yield` becomes the method's return, handled below.
                errOccurred = llvm::any_of(body, [&](Operation &op) {
                  if (isa<YieldOp>(op))
                    return false;
                  return state.lowerOpToMojo(&op).failed();
                });
                if (errOccurred || !returnsValue)
                  return;

                // The method's generic `dtype` isn't statically known to equal
                // the yielded value's own dtype (which comes from the capture
                // tiles' literals), so rebind on the way out; the two are equal
                // at every instantiation.
                auto yieldOp = cast<YieldOp>(body.getTerminator());
                MojoValue result =
                    state.getMojoValueFor(yieldOp.getOperands().front());
                state.file.declarations().returnsValue(result.rebind(simdType));
              });
        });
  }

  if (errOccurred)
    return failure();

  // Instantiate the functor: per capture, the comptime `StaticTensorSpec` and
  // the tile field, in the declared order. The spec param's inferred
  // rank/layout are resolved from each passed spec.
  SmallVector<MojoValue> comptimeArgs;
  SmallVector<MojoValue> instanceArgs;
  for (const FusedCaptureInfo &capture : captureInfos) {
    comptimeArgs.push_back(capture.spec);
    instanceArgs.push_back(capture.tile);
  }
  // Shape captures' `Coord`s follow the tiles, in the trailing field order the
  // struct was declared with.
  for (MojoValue shapeArg : shapeCaptureArgs)
    instanceArgs.push_back(shapeArg);
  return state.file->var(structNameVal[comptimeArgs](instanceArgs));
}

// The monoid of `fold` at SIMD width `width`, its dtype parameters bound from
// the fold's `params`.
static FailureOr<MojoValue>
monoidType(EmitMojoState &state, RowwiseReduceOp fold, const MojoValue &width) {
  KernelDeclAdaptor adaptor(
      state.registry.lookupKernelBySymName(fold.getMonoid()));
  StringRef widthParam = adaptor.reduction->getWidthParam().getValue();
  DictionaryAttr bound = fold.getParamsAttr();
  ASSERT_STREAM(!widthParam.empty() && bound,
                "`declVerifyReduction` requires a width parameter and "
                "`mogg-rowwise-bind-monoids` binds the parameters");
  SmallVector<MojoValue> params;
  for (NamedAttribute param : bound) {
    ErrorOr<DType> dtype =
        M::MO::fromMLIRType(cast<TypeAttr>(param.getValue()).getValue());
    ASSERT_STREAM(!dtype.isError(),
                  "`mogg-rowwise-bind-monoids` binds dtype parameters only");
    params.push_back(MojoValue(param.getName().getValue())
                         .equal(state.mlirDTypeToMojoType(*dtype)));
  }
  params.push_back(MojoValue(widthParam).equal(width));
  return MojoValue(fold.getMonoid())[params];
}

// Binds the rowwise-body values `region` reads to their value inside a lambda
// of width `width`: a constant splats again at that width, and any other value,
// computed once per row at `params.simd_width`, reads its first `width` lanes.
// Runs inside the lambda's `ValueScope`.
static LogicalResult bindRowValues(EmitMojoState &state, Region &region,
                                   const MojoValue &width) {
  llvm::SetVector<Value> values;
  region.walk([&](Operation *op) {
    for (Value operand : op->getOperands())
      if (Operation *def = operand.getDefiningOp();
          def &&
          def->getBlock() == state.currentRegion<RowwiseBodyRegion>().body)
        values.insert(operand);
  });
  for (Value value : values) {
    if (auto constant = value.getDefiningOp<ConstantScalarOp>()) {
      if (failed(state.lowerOpToMojo(constant)))
        return failure();
      continue;
    }
    // A cache is the Row's handle, not a value of the row.
    if (value.getDefiningOp<RowwiseCacheOp>())
      continue;
    // <value>.slice[width]()
    state.setMojoValueFor(value,
                          state.getMojoValueFor(value).get("slice")[width]({}));
  }
  return success();
}

// Lowers the body of `phase` inside a phase lambda of width `width`, at the
// element index `idx`, reading the row's tile as `tile`. Its loads use the
// Row's alignment:
//
//   comptime al = Context[params].element_alignment[dtype, w]()
static LogicalResult lowerPhaseBody(EmitMojoState &state,
                                    RowwisePhaseOpInterface phase,
                                    const MojoValue &width,
                                    const MojoValue &tile) {
  const RowwiseBodyRegion &info = state.currentRegion<RowwiseBodyRegion>();
  MojoValue alignment =
      state.file->comptime(kStructRowwiseContext[info.params].get(
          kParameterElementAlignment)[{info.dtype, width}]({}));
  auto parametersScope =
      state.enterRegion<ElementwiseLambdaRegion>(width, alignment);
  state.setMojoValueFor(phase.getIndexArg(), "idx");
  if (failed(bindRowValues(state, phase->getRegion(0), width)))
    return failure();
  state.currentRegion<RowwiseBodyRegion>().tile = tile;
  for (Operation &op : phase->getRegion(0).front().without_terminator())
    if (failed(state.lowerOpToMojo(&op)))
      return failure();
  return success();
}

// What a phase's closure reads as `tile`: the row's tile, or the cache it
// reads. A phase that reads a cache calls the Row's cached overload, which
// takes the cache first and the cache's `compute` last:
//
//   row.<call>(<closure>, load)                     the tile
//   row.<call>(cache, <closure>, load, compute)     a cache
struct PhaseTile {
  MojoValue dtype;
  RowwiseCacheOp cache;

  SmallVector<MojoValue> callArgs(EmitMojoState &state,
                                  const MojoValue &closure) {
    const RowwiseBodyRegion &info = state.currentRegion<RowwiseBodyRegion>();
    if (!cache)
      return {closure, info.load};
    return {state.getMojoValueFor(cache.getResult()), closure, info.load,
            info.cacheComputes.lookup(cache.getResult())};
  }
};

// The Mojo dtype `cache` keeps; its verifier checks it is one.
static MojoValue cachedDType(EmitMojoState &state, RowwiseCacheOp cache) {
  ErrorOr<DType> dtype = M::MO::fromMLIRType(cache.getType().getElementType());
  ASSERT_STREAM(!dtype.isError(), << "a verified cache keeps a dtype");
  return state.mlirDTypeToMojoType(*dtype);
}

static PhaseTile phaseTile(EmitMojoState &state,
                           RowwisePhaseOpInterface phase) {
  RowwiseCacheOp cache = phase.getReadCache();
  return {cache ? cachedDType(state, cache)
                : state.currentRegion<RowwiseBodyRegion>().dtype,
          cache};
}

// Appends a launch's width limit to its arguments: a static one as an `Idx`,
// a run-time one as the largest power of two dividing its dims (widths are
// powers of two, so that is all the launch needs, not their GCD).
static void appendMaxSimdWidthArg(SmallVectorImpl<MojoValue> &arguments,
                                  std::optional<int64_t> maxSimdWidth,
                                  Value dynamicMaxSimdWidth,
                                  EmitMojoState &state) {
  if (maxSimdWidth)
    arguments.push_back(kArgMaxSimdWidth.equal(kAliasIdx[*maxSimdWidth]));
  if (!dynamicMaxSimdWidth)
    return;
  MojoValue divisor = state.file->var(
      kFnPow2DivisorOfDims({state.getMojoValueFor(dynamicMaxSimdWidth)}));
  MojoValue scalarInt = scalarOfDType(kStructDType.get(kEnumDTypeInt));
  arguments.push_back(kArgMaxSimdWidth.equal(scalarInt({divisor})));
}

// The launch's arguments; a width limit is passed as on `_foreach`.
static SmallVector<MojoValue>
rowwiseLaunchArgs(CallRowwiseOp op, EmitMojoState &state, MojoValue bodyFn,
                  MojoValue shape, MojoValue context) {
  SmallVector<MojoValue> arguments = {bodyFn, shape, context};
  appendMaxSimdWidthArg(arguments, op.getMaxSimdWidth(),
                        op.getDynamicMaxSimdWidth(), state);
  return arguments;
}

// Prints the kernel as a Row API body and launches it. The body and its
// closures are always inlined, so the row loop makes no call per row:
//
//   @inline(.always)
//   def body[params](row_coords, mut row_ctx) {var}:                    (1)
//     <each op of the body, in order: the tile prints the `load`        (2)
//      closure and the Row; folds, map phases, per-row loads and the
//      emit print themselves; any other row-level op runs once per row,
//      at params.simd_width>
//   mogg.call.rowwise[SimdMonoid, dtype, accum, axis = ..., ...](       (3)
//       body, shape, ctx)
LogicalResult CallRowwiseOp::emitMojo(EmitMojoState &state) {
  RowwiseTileOp tile = getTile();
  ASSERT_STREAM(tile && getAccum() && getNumPhases() && getDtypeSize() &&
                    getSimdMonoid(),
                "a rowwise body reaches emit only after "
                "`mogg-rowwise-set-launch-params`");
  ErrorOr<DType> dtypeOr = M::MO::fromMLIRType(tile.getType().getElementType());
  ErrorOr<DType> accumOr = M::MO::fromMLIRType(*getAccum());
  ASSERT_STREAM(!dtypeOr.isError() && !accumOr.isError(),
                "`mogg-rowwise-set-launch-params` binds the tile's dtype and "
                "accumulation dtype");
  MojoValue dtype = state.mlirDTypeToMojoType(*dtypeOr);
  MojoValue accum = state.mlirDTypeToMojoType(*accumOr);

  MojoValue shape = state.getMojoValueFor(getShape());
  MojoValue context = state.getMojoValueFor(getDeviceContext());
  FailureOr<SmallVector<FusedCaptureInfo>> captureInfosOr =
      collectFusedCaptureInfos(state, *this, getCapturing());
  if (failed(captureInfosOr))
    return failure();

  Block &body = getBody().front();
  ArrayRef<BlockArgument> args = body.getArguments();
  for (auto [arg, info] : llvm::zip(args, *captureInfosOr))
    state.setFusedTensorArgFor(arg,
                               {info.tile, info.spec.get(kParameterAlignment)});

  SmallVector<RowwiseReduceOp> folds =
      llvm::to_vector(body.getOps<RowwiseReduceOp>());
  auto simdFold = llvm::find_if(folds, [&](RowwiseReduceOp fold) {
    return fold.getMonoidAttr() == getSimdMonoidAttr();
  });
  ASSERT_STREAM(simdFold != folds.end(),
                "`mogg-rowwise-set-launch-params` picks a bound fold's monoid");
  FailureOr<MojoValue> simdMonoid = monoidType(state, *simdFold, 1);
  if (failed(simdMonoid))
    return failure();

  // `Idx[cols]` when the axis is static, else `Int(shape[axis].value())`.
  int64_t axis = getAxis();
  MojoValue axisSize = getCols() ? EmitMojoState::getComptimeIdx(*getCols())
                                 : kStructInt({shape[axis].get("value")({})});

  NamedMojoDef rowCtxArg =
      NamedMojoDef::asVerbatim("row_ctx", kStructRowwiseContext["params"]);
  rowCtxArg.argConvention = "mut";
  bool failedToLower = false;

  // (1) def body[params](row_coords, mut row_ctx) {var}:
  MojoValue bodyFn = state.file->lambda(
      "body_",
      {NamedMojoDef::asVerbatim("params", kStructRowwiseContextParams)},
      {NamedMojoDef::asVerbatim("row_coords", kStructCoord), rowCtxArg},
      /*returnType=*/std::nullopt, MojoBuilder::LambdaInline::kAlways,
      /*raises=*/false,
      /*captureConvention=*/"var", [&](const FunctionBody &) {
        EmitMojoState::ValueScope bodyScope(state);
        MojoValue params("params");
        // comptime rank = row_coords.rank
        MojoValue rank =
            state.file->comptime(MojoValue("row_coords").get("rank"));
        MojoValue rowCoord =
            kAliasDynamicCoord[{kStructDType.get(kEnumDTypeInt), rank}];

        auto rowwiseBodyScope = state.enterRegion<RowwiseBodyRegion>(
            &body, params, rank, rowCoord, axisSize, dtype, accum);

        // (2) The body's ops, in order.
        auto rowLevelScope = state.enterRegion<ElementwiseLambdaRegion>(
            params.get(kParameterSimdWidth), 1);
        for (Operation &op : body)
          if (failed(state.lowerOpToMojo(&op))) {
            failedToLower = true;
            return;
          }
      });
  if (failedToLower)
    return failure();

  // (3) mogg.call.rowwise[SimdMonoid, dtype, accum, ...](body, shape, ctx)
  PrimitiveDeclOp launch = state.registry.lookupPrimitive(getOperationName());
  state.file->call(primitiveMojoName(launch),
                   {*simdMonoid, dtype, accum, MojoValue("axis").equal(axis),
                    MojoValue("num_phases").equal(MojoValue(*getNumPhases())),
                    MojoValue("computationally_expensive")
                        .equal(getComputationallyExpensive()),
                    MojoValue("dtype_size").equal(MojoValue(*getDtypeSize()))},
                   rowwiseLaunchArgs(*this, state, bodyFn, shape, context));
  return success();
}

// Prints the tile as the Row's `load` closure, and the Row, which reads the
// row through it:
//
//   @inline(.always)
//   def load[width, alignment](idx) -> SIMD[dtype, width]:              (1)
//     <body at idx, each load at width and alignment>
//     return <the yielded value>                                        (2)
//   var row = Row[params, accum, dtype, axis, rank, keep_tile](         (3)
//       row_coords, Idx[cols], row_ctx, load)
LogicalResult RowwiseTileOp::emitMojo(EmitMojoState &state) {
  RowwiseBodyRegion &info = state.currentRegion<RowwiseBodyRegion>();
  auto call = cast<CallRowwiseOp>(getOperation()->getParentOp());
  Block &body = getBody().front();

  // (1) def load[width, alignment](idx) -> SIMD[dtype, width]:
  bool failedToLower = false;
  info.load = state.file->lambda(
      "load_",
      {NamedMojoDef::asVerbatim(kParameterWidth, kStructInt),
       NamedMojoDef::asVerbatim(kParameterAlignment, kStructInt)},
      {NamedMojoDef::asVerbatim("idx", info.rowCoord)},
      kStructSIMD[{info.dtype, kParameterWidth}],
      MojoBuilder::LambdaInline::kAlways, false, "var",
      [&](const FunctionBody &functionBody) {
        auto parametersScope = state.enterRegion<ElementwiseLambdaRegion>(
            /*width=*/functionBody.parameter(kParameterWidth),
            /*alignment=*/functionBody.parameter(kParameterAlignment));
        EmitMojoState::ValueScope scope(state);
        state.setMojoValueFor(body.getArgument(0), "idx");
        MojoValue width = functionBody.parameter(kParameterWidth);
        if (failed(bindRowValues(state, getBody(), width))) {
          failedToLower = true;
          return;
        }
        for (Operation &op : body.without_terminator())
          if (failed(state.lowerOpToMojo(&op))) {
            failedToLower = true;
            return;
          }
        // (2) return <the yielded value>
        state.file->returnsValue(state.getMojoValueFor(
            cast<YieldOp>(body.getTerminator()).getOperand(0)));
      });
  if (failedToLower)
    return failure();

  // (3) var row = Row[params, accum, dtype, axis, rank, keep_tile](...)
  MojoValue axis(call.getAxis());
  info.row = state.file->var(
      kStructRowwiseRow[{info.params, info.accum, info.dtype, axis, info.rank,
                         MojoValue("keep_tile").equal(call.getKeepTile())}](
          {"row_coords", info.axisSize, "row_ctx", info.load}),
      /*cache=*/false);

  // Row-level ops index the row with the reduced coordinate pinned to 0, as
  // `emit` does: at_axis[axis](row.row_coord, 0)
  state.setMojoValueFor(
      info.body->getArguments().back(),
      kFuncRowwiseAtAxis[axis]({info.row.get("row_coord"), 0}));
  return success();
}

// Prints the load of each row's lane:
//
//   var v = <tensor>[row index] at params.emit_tile_width
LogicalResult RowwiseLoadLaneOp::emitMojo(EmitMojoState &state) {
  const RowwiseBodyRegion &info = state.currentRegion<RowwiseBodyRegion>();
  state.setMojoValueFor(getResult(),
                        state.file->var(simdLoadFromCapture(
                            state.getFusedTensorArgFor(getTensor()),
                            info.params.get("emit_tile_width"), 1,
                            state.getMojoValueFor(getIndex()))));
  return success();
}

// Prints the lane spread over the folds' width with the op's primitive:
//
//   var vw = _rowwise_splat_lane(row, v)
LogicalResult RowwiseSplatLaneOp::emitMojo(EmitMojoState &state) {
  PrimitiveDeclOp splat = state.registry.lookupPrimitive(getOperationName());
  ASSERT_STREAM(splat, "Primitive not found for " << getOperationName());
  state.setMojoValueFor(getResult(),
                        state.file->var(MojoValue(primitiveMojoName(splat))(
                            {state.currentRegion<RowwiseBodyRegion>().row,
                             state.getMojoValueFor(getInput())})));
  return success();
}

// Prints the fold:
//
//   @inline(.always)
//   def contribute[w](tile: SIMD[dtype, w], idx) -> SIMD[accum, w]:     (1)
//     comptime al = Context[params].element_alignment[dtype, w]()
//     <fold body, reading `tile`>
//     return contribution.cast[accum]()   # only when narrower than accum
//   var acc = row.reduce[Monoid[..., W = params.simd_width]](           (2)
//       contribute, load)
//
// `dtype` and the call's arguments are a cache's when the fold reads one
// (`PhaseTile`).
LogicalResult RowwiseReduceOp::emitMojo(EmitMojoState &state) {
  ASSERT_STREAM(getFieldsAttr(),
                "a fold reaches emit only after `mogg-rowwise-bind-monoids`");
  const RowwiseBodyRegion &info = state.currentRegion<RowwiseBodyRegion>();
  auto yield = cast<YieldOp>(getBody().front().getTerminator());
  PhaseTile tile = phaseTile(state, *this);

  // (1) def contribute[w](tile: SIMD[dtype, w], idx) -> SIMD[accum, w]:
  bool failedToLower = false;
  MojoValue contribute = state.file->lambda(
      "contribute_",
      {NamedMojoDef::asVerbatim(kParameterTileWidth, kStructInt)},
      {NamedMojoDef::asVerbatim("tile",
                                kStructSIMD[{tile.dtype, kParameterTileWidth}]),
       NamedMojoDef::asVerbatim("idx", info.rowCoord)},
      kStructSIMD[{info.accum, kParameterTileWidth}],
      MojoBuilder::LambdaInline::kAlways, false, "var",
      [&](const FunctionBody &functionBody) {
        EmitMojoState::ValueScope scope(state);
        MojoValue width = functionBody.parameter(kParameterTileWidth);
        if (failed(lowerPhaseBody(state, *this, width,
                                  functionBody.arguments[0].resolvedName))) {
          failedToLower = true;
          return;
        }
        // return <contribution>, in the call's accumulation type
        Value contribution = yield.getOperand(0);
        MojoValue returned = state.getMojoValueFor(contribution);
        if (cast<SimdType>(contribution.getType()).getElementType() !=
            *getOperation()->getParentOfType<CallRowwiseOp>().getAccum())
          returned = SIMDRef(returned).cast(info.accum);
        state.file->returnsValue(returned);
      });
  if (failedToLower)
    return failure();

  // (2) var acc = row.reduce[Monoid[..., W = params.simd_width]](...)
  FailureOr<MojoValue> monoid =
      monoidType(state, *this, info.params.get(kParameterSimdWidth));
  if (failed(monoid))
    return failure();
  MojoValue folded = state.file->var(
      info.row.get("reduce")[*monoid](tile.callArgs(state, contribute)),
      /*cache=*/false);
  // acc.<field>
  for (auto [result, field] : llvm::zip(getResults(), getFieldsAttr()))
    state.setMojoValueFor(result,
                          folded.get(cast<StringAttr>(field).getValue()));
  return success();
}

// Prints the map phase:
//
//   @inline(.always)
//   def elementwise[w](tile: SIMD[dtype, w], idx):                      (1)
//     comptime al = Context[params].element_alignment[dtype, w]()
//     <map body, reading row values as .slice[w]()>
//   row.elementwise(elementwise, load)                                  (2)
LogicalResult RowwiseMapOp::emitMojo(EmitMojoState &state) {
  const RowwiseBodyRegion &info = state.currentRegion<RowwiseBodyRegion>();
  PhaseTile tile = phaseTile(state, *this);

  // (1) def elementwise[w](tile: SIMD[dtype, w], idx):
  bool failedToLower = false;
  MojoValue elementwise = state.file->lambda(
      "elementwise_",
      {NamedMojoDef::asVerbatim(kParameterTileWidth, kStructInt)},
      {NamedMojoDef::asVerbatim("tile",
                                kStructSIMD[{tile.dtype, kParameterTileWidth}]),
       NamedMojoDef::asVerbatim("idx", info.rowCoord)},
      /*returnType=*/std::nullopt, MojoBuilder::LambdaInline::kAlways, false,
      "var", [&](const FunctionBody &functionBody) {
        EmitMojoState::ValueScope scope(state);
        MojoValue width = functionBody.parameter(kParameterTileWidth);
        failedToLower = failed(lowerPhaseBody(
            state, *this, width, functionBody.arguments[0].resolvedName));
      });
  if (failedToLower)
    return failure();

  // (2) row.elementwise(elementwise, load)
  state.file->call(info.row.get("elementwise"), {},
                   tile.callArgs(state, elementwise));
  return success();
}

// Prints the cache as the Row's `cache`, which runs `compute` once per
// element and keeps the result for the phases that read it:
//
//   @inline(.always)
//   def compute[w](tile: SIMD[dtype, w], idx) -> SIMD[T, w]:           (1)
//     comptime al = Context[params].element_alignment[dtype, w]()
//     <cache body, reading `tile` and row values as .slice[w]()>
//     return <the yielded value>
//   var cache = row.cache[T, shared](compute)                           (2)
LogicalResult RowwiseCacheOp::emitMojo(EmitMojoState &state) {
  RowwiseBodyRegion &info = state.currentRegion<RowwiseBodyRegion>();
  MojoValue cached = cachedDType(state, *this);
  auto yield = cast<YieldOp>(getBody().front().getTerminator());

  // (1) def compute[w](tile: SIMD[dtype, w], idx) -> SIMD[T, w]:
  bool failedToLower = false;
  MojoValue compute = state.file->lambda(
      "compute_", {NamedMojoDef::asVerbatim(kParameterTileWidth, kStructInt)},
      {NamedMojoDef::asVerbatim("tile",
                                kStructSIMD[{info.dtype, kParameterTileWidth}]),
       NamedMojoDef::asVerbatim("idx", info.rowCoord)},
      kStructSIMD[{cached, kParameterTileWidth}],
      MojoBuilder::LambdaInline::kAlways, false, "var",
      [&](const FunctionBody &functionBody) {
        EmitMojoState::ValueScope scope(state);
        MojoValue width = functionBody.parameter(kParameterTileWidth);
        if (failed(lowerPhaseBody(state, *this, width,
                                  functionBody.arguments[0].resolvedName))) {
          failedToLower = true;
          return;
        }
        // return <the yielded value>
        state.file->returnsValue(state.getMojoValueFor(yield.getOperand(0)));
      });
  if (failedToLower)
    return failure();

  // (2) var cache = row.cache[T, shared](compute)
  info.cacheComputes[getResult()] = compute;
  MojoValue cache = info.row.get(
      "cache")[{cached, MojoValue("shared").equal(MojoValue(getShared()))}](
      {compute});
  state.setMojoValueFor(getResult(), state.file->var(cache, /*cache=*/false));
  return success();
}

// The phase's closure gets the cached value as its argument, so a read at its
// own element prints nothing (1). Another element of a shared cache is read
// from the row it keeps (2):
//
//   tile                                                                (1)
//   cache.load[w](at_axis[axis](idx, Int(idx[axis]) + offset),          (2)
//                 load, compute)
LogicalResult RowwiseCacheLoadOp::emitMojo(EmitMojoState &state) {
  RowwiseBodyRegion &info = state.currentRegion<RowwiseBodyRegion>();
  // (1) tile
  if (getOffset() == 0) {
    state.setMojoValueFor(getResult(), info.tile);
    return success();
  }
  // (2) cache.load[w](at_axis[axis](idx, Int(idx[axis]) + offset), ...)
  auto phase = getOperation()->getParentOfType<RowwisePhaseOpInterface>();
  MojoValue idx = state.getMojoValueFor(phase.getIndexArg());
  MojoValue axis(
      uint64_t(getOperation()->getParentOfType<CallRowwiseOp>().getAxis()));
  MojoValue column =
      MojoValue(kStructInt)({idx[axis]}) + MojoValue(getOffsetAttr().getInt());
  MojoValue moved = kFuncRowwiseAtAxis[axis]({idx, column});
  MojoValue width = state.currentRegion<ElementwiseLambdaRegion>().width();
  state.setMojoValueFor(
      getResult(),
      state.file->var(
          state.getMojoValueFor(getCache())
              .get("load")[width](
                  {moved, info.load, info.cacheComputes.lookup(getCache())})));
  return success();
}

// Prints the per-row stores:
//
//   @inline(.always)
//   def write(oc):                                                      (1)
//     <the emit's ops at oc, reading row values as
//      .slice[params.emit_tile_width]()>
//   row.emit(write)                                                     (2)
LogicalResult RowwiseEmitOp::emitMojo(EmitMojoState &state) {
  const RowwiseBodyRegion &info = state.currentRegion<RowwiseBodyRegion>();
  MojoValue emitWidth = info.params.get("emit_tile_width");

  // (1) def write(oc):
  bool failedToLower = false;
  MojoValue write = state.file->lambda(
      "write_", {}, {NamedMojoDef::asVerbatim("oc", info.rowCoord)},
      /*returnType=*/std::nullopt, MojoBuilder::LambdaInline::kAlways, false,
      "var", [&](const FunctionBody &) {
        auto parametersScope =
            state.enterRegion<ElementwiseLambdaRegion>(emitWidth, 1);
        EmitMojoState::ValueScope scope(state);
        state.setMojoValueFor(info.body->getArguments().back(), "oc");
        if (failed(bindRowValues(state, getBody(), emitWidth))) {
          failedToLower = true;
          return;
        }
        for (Operation &op : getBody().front())
          if (failed(state.lowerOpToMojo(&op))) {
            failedToLower = true;
            return;
          }
      });
  if (failedToLower)
    return failure();

  // (2) row.emit(write)
  state.file->call(info.row.get("emit"), {}, {write});
  return success();
}

// The phase's closure gets the tile as its argument; the read prints
// nothing: tile
LogicalResult RowwiseTileLoadOp::emitMojo(EmitMojoState &state) {
  state.setMojoValueFor(getResult(),
                        state.currentRegion<RowwiseBodyRegion>().tile);
  return success();
}

/// Whether an epilogue body does nothing but hand the kernel's value back
/// (compute) or store it untouched at the kernel's index into the store
/// target (store): the pass-through epilogue `MOToMAP` gives every output.
/// Body args: the kernel's value, its index, then the captures, the first of
/// which is the store target.
static bool isPassThroughEpilogueBody(Block &body) {
  constexpr unsigned kValueArg = 0;
  constexpr unsigned kIndexArg = 1;
  constexpr unsigned kStoreTargetArg = 2;
  if (!llvm::hasSingleElement(body))
    return false;
  Value value = body.getArgument(kValueArg);
  if (auto yield = dyn_cast<YieldOp>(body.front()))
    return yield.getNumOperands() == 1 && yield.getOperand(0) == value;
  auto store = dyn_cast<TensorStoreOp>(body.front());
  return store && store.getValue() == value &&
         store.getIndex() == body.getArgument(kIndexArg) &&
         store.getTensor() == body.getArgument(kStoreTargetArg);
}

/// The tile counterpart of `isPassThroughEpilogueBody`.
static bool isPassThroughTileBody(Block &body) {
  constexpr unsigned kValueArg = 0;
  constexpr unsigned kCoordArg = 1;
  constexpr unsigned kStoreTargetArg = 2;
  if (!llvm::hasSingleElement(body))
    return false;
  Value value = body.getArgument(kValueArg);
  if (auto yield = dyn_cast<YieldOp>(body.front()))
    return yield.getNumOperands() == 1 && yield.getOperand(0) == value;
  auto store = dyn_cast<TileStoreOp>(body.front());
  return store && store.getValue() == value &&
         store.getCoord() == body.getArgument(kCoordArg) &&
         body.getNumArguments() > kStoreTargetArg &&
         store.getTensor() == body.getArgument(kStoreTargetArg);
}

bool TensorCreateEpilogueOp::recomputesValue() {
  return !isPassThroughEpilogueBody(getBody().front());
}

bool TileCreateEpilogueOp::recomputesValue() {
  return !isPassThroughTileBody(getBody().front());
}

static std::optional<MojoValue> scalarConstantAttrToMojoLiteral(TypedAttr attr);

/// The call expression for `op`'s elementwise kernel on `inputs`, through the
/// kernel's `kind` function. `extraParams` follow the inferred parameters.
static FailureOr<MojoValue>
emitElementwiseCallExpr(EmitMojoState &state, CallElementwiseOp op,
                        KernelFunctionKind kind, ArrayRef<MojoValue> inputs,
                        ArrayRef<MojoValue> extraParams = {}) {
  KernelDeclAdaptor ewAdaptor(
      state.registry.lookupKernelBySymName(op.getCallee()));
  const KernelDeclFunctionAdaptor *ewFnAdaptor = ewAdaptor.getFunction(kind);
  if (!ewFnAdaptor)
    return op.emitOpError("kernel has no ")
           << stringifyKernelFunctionKind(kind) << " function";

  auto outputs = op.getOutputs();
  if (outputs.size() != 1)
    return op.emitError(
        "elementwise with outputs size != 1 not supported for EmitMojo");
  Value outputVal = outputs.front();

  std::optional<StringRef> maybeDtypeParamName =
      EmitMojoState::getResultParamNameFor(*ewFnAdaptor, kParameterDType);
  auto inferParam = [&](StringRef paramName) -> ErrorOr<MojoValue> {
    if (maybeDtypeParamName.has_value() && paramName == *maybeDtypeParamName) {
      ErrorOr<DType> resultTyOr = M::MO::fromMLIRType(
          cast<ElementTypeInterface>(outputVal.getType()).getElementType());
      if (resultTyOr.isError())
        return Error("invalid output type can't be converted to mojo dtype");
      return state.mlirDTypeToMojoType(*resultTyOr);
    }
    return state.inferDefaultKernelParamValue(op, paramName);
  };
  auto maybeParams = inferKernelParameters(ewAdaptor, kind, inferParam);
  if (maybeParams.isError())
    return op.emitError() << "Failed to infer all the kernel parameters: "
                          << maybeParams.takeError();

  SmallVector<MojoValue> params(maybeParams->functionParameters);
  params.append(extraParams.begin(), extraParams.end());
  return MojoValue(ewFnAdaptor->fullyResolvedName.strref())[params](inputs);
}

/// A capture's static shape, from its `mogg.tensor.create*` op.
static MOSH::ShapeAttr captureShape(Value tensor) {
  Operation *def = tensor.getDefiningOp();
  if (auto op = dyn_cast_or_null<TensorCreateOp>(def))
    return op.getShapeAttr();
  if (auto op = dyn_cast_or_null<TensorCreateSliceOp>(def))
    return op.getOutShape();
  if (auto op = dyn_cast_or_null<TensorCreateStaticSliceOp>(def))
    return op.getStaticOutShape();
  if (auto op = dyn_cast_or_null<TensorCreateBroadcastOp>(def))
    return op.getStaticOutShape();
  if (auto op = dyn_cast_or_null<TensorCreateTransposeOp>(def))
    return op.getOutShape();
  if (auto op = dyn_cast_or_null<TensorCreateReshapeOp>(def))
    return op.getStaticOutShape();
  return {};
}
namespace {

/// The tile epilogue fusion-struct flavors, one per trait in
/// tile_fusion_traits.mojo.
enum class TileFusionKind {
  /// `ComputeOutputFusionTile`: returns the tile for the kernel to store.
  Compute,
  /// `OutputFusionTile`: owns the store.
  Store,
};

struct TileCapture {
  /// A `mogg.tensor.create*` result, and the body argument standing for it.
  Value tensor;
  BlockArgument arg;
  DType dtype;
  SmallVector<int64_t> dims;
  /// The `N` of the struct's `spec_N` / `tile_N` names.
  unsigned idx;

  unsigned rank() const { return dims.empty() ? 1 : dims.size(); }
};
} // namespace

static FailureOr<TileCapture> makeTileCapture(Operation *op, Value tensor,
                                              BlockArgument arg, unsigned idx) {
  auto create = tensor.getDefiningOp<TensorCreateInterface>();
  MOSH::ShapeAttr shape = captureShape(tensor);
  if (!create || !shape)
    return op->emitOpError("capture must be a mogg.tensor.create(.slice|"
                           ".broadcast|.transpose|.reshape) result");
  ErrorOr<DType> dtypeOr = M::MO::fromMLIRType(create.getElementType());
  if (dtypeOr.isError())
    return op->emitOpError("failed to convert capture dtype to Mojo");
  return TileCapture{tensor, arg, *dtypeOr, shape.getIntDims(), idx};
}

/// The tile of `field` at `tile_coords`, `get_kernel_tile_shape` big. The
/// kernel must use the same shape (TODO(GEX-4467)).
static MojoValue emitCaptureTileAt(MojoBuilder &declarations,
                                   const MojoValue &field, unsigned rank,
                                   StringRef device) {
  MojoValue tileShape = declarations.comptime(kFnGetKernelTileShape[{
      kParameterDType, MojoValue(device.str()).quote()}]());
  SmallVector<MojoValue> tileDims;
  SmallVector<MojoValue> coordArgs;
  for (unsigned d = 0; d < rank; ++d) {
    tileDims.push_back(tileShape[d]);
    coordArgs.push_back(kStructInt({kParameterTileCoords[d]}));
  }
  MojoValue coord = kStructCoord(coordArgs);
  return declarations.var(field.get("tile")[tileDims]({coord}),
                          /*cache=*/false);
}

/// Stages the tile of `field` into storage shaped like `layoutSrc` with the
/// method's load copier. `cache=false`: each load needs its own storage.
static MojoValue emitTileCopierLoad(MojoBuilder &declarations,
                                    const MojoValue &field, unsigned rank,
                                    llvm::StringRef layoutSrc,
                                    StringRef device) {
  TileTensorRef dstTile{layoutSrc.str()};
  MojoValue storage =
      declarations.var(TileTensorRef::makeStorage(), /*cache=*/false);
  MojoValue dst =
      declarations.var(TileTensorRef::fromMutStorage(storage, dstTile.layout()),
                       /*cache=*/false);
  MojoValue src = emitCaptureTileAt(declarations, field, rank, device);
  declarations.call(kParameterCopier.get("copy"), {},
                    {dst, TileTensorRef(src).castToSrcAddressSpace()});
  return declarations.var(
      TileTensorRef::fromGenericStorage(storage, dstTile.layout()),
      /*cache=*/false);
}

/// The trait method's signature for `lane`, which must match the trait
/// (tile_fusion_traits.mojo).
static void
emitTileFusionMethodSignature(TileFusionKind lane,
                              SmallVectorImpl<NamedMojoDef> &methodParameters,
                              SmallVectorImpl<NamedMojoDef> &methodArgs,
                              std::optional<MojoValue> &returnType) {
  bool isStore = lane == TileFusionKind::Store;
  MojoValue tileTensorType = kStructTileTensor[{
      kParameterDType, kParameterLayoutType, kComptimeMutAnyOrigin}];

  methodParameters.assign({
      NamedMojoDef::asVerbatim(kParameterDType, kStructDType),
      NamedMojoDef::asVerbatim(kParameterRank, kStructInt),
      NamedMojoDef::asVerbatim(kParameterLayoutType, kStructTensorLayout),
      // The runtime arg below is `copier: Copier`; the names must differ.
      NamedMojoDef::asVerbatim(kParameterCopierType, kStructTileCopier),
  });
  if (isStore)
    methodParameters.push_back(
        NamedMojoDef::asVerbatim(kParameterStoreCopierType, kStructTileCopier));

  methodArgs.push_back(NamedMojoDef::asVerbatim(kParameterSelf));
  methodArgs.push_back(NamedMojoDef::asVerbatim(
      kParameterTileCoords,
      kAliasDynamicCoord[{kStructDType.get(kEnumDTypeInt), kParameterRank}]));
  methodArgs.push_back(
      NamedMojoDef::asVerbatim(kParameterCopier, kParameterCopierType));
  if (isStore)
    methodArgs.push_back(NamedMojoDef::asVerbatim(kParameterStoreCopier,
                                                  kParameterStoreCopierType));
  methodArgs.push_back(NamedMojoDef::asVerbatim(kParameterVal, tileTensorType));
  if (!isStore)
    returnType = tileTensorType;
}

/// Declares a tile fusion struct for `lane`'s trait and translates `body` into
/// its method, returning the struct's name. `value` is the kernel's incoming
/// tile (epilogue lanes), and `storeTarget` the argument the body stores to.
static FailureOr<MojoValue>
emitTileFusionStruct(Operation *op, EmitMojoState &state, TileFusionKind lane,
                     Block &body, ArrayRef<TileCapture> captures, Value index,
                     Value value, Value storeTarget, DType dtype,
                     StringRef device) {
  bool isStore = lane == TileFusionKind::Store;

  // Local staging tiles are allocated with the method's `dtype`.
  for (const TileCapture &cap : captures)
    if (cap.dtype != dtype)
      return op->emitOpError("a tile fusion requires every captured operand "
                             "to share one dtype");

  // The rank is inferred: a view's spec (a broadcast, say) carries a symbolic
  // one.
  SmallVector<std::pair<MojoValue, MojoValue>> parameters;
  SmallVector<std::pair<MojoValue, MojoValue>> fields;
  DenseMap<Value, MojoValue> fieldFor;
  DenseMap<Value, const TileCapture *> captureFor;
  for (const TileCapture &cap : captures) {
    std::string ci = std::to_string(cap.idx);
    std::string dtypeText = state.mlirDTypeToMojoType(cap.dtype).text;
    parameters.push_back(
        {MojoValue("spec_" + ci),
         llvm::formatv("{0}[{1}, _, ...]", kStructStaticTensorSpec, dtypeText)
             .str()});
    fields.push_back(
        {MojoValue("tile_" + ci),
         TileTensorRef::captureFieldType(dtypeText, "Self.spec_" + ci)});
    fieldFor[cap.arg] = kParameterSelf.get("tile_" + ci);
    captureFor[cap.arg] = &cap;
  }

  StringRef traitName =
      isStore ? kTraitOutputFusionTile : kTraitComputeOutputFusionTile;

  MojoBuilder &declarations = state.file.declarations();
  MojoValue name =
      declarations.newVar(declarations.getIdentifier("FusionStruct"));
  bool errOccurred = false;
  {
    auto declarationScope = state.file.enterDeclarations();
    declarations.structDecl(name, parameters, {traitName}, fields, [&]() {
      SmallVector<NamedMojoDef> methodParams;
      SmallVector<NamedMojoDef> methodArgs;
      std::optional<MojoValue> returnType;
      emitTileFusionMethodSignature(lane, methodParams, methodArgs, returnType);

      declarations.def(
          MojoValue(isStore ? "store" : "compute"), methodParams, methodArgs,
          returnType, /*exported=*/false, /*raises=*/false,
          /*isAlwaysInline=*/true, [&](const FunctionBody &) {
            DenseMap<Value, MojoValue> tileFor;
            DenseMap<Value, MojoValue> scalarFor;
            if (value)
              tileFor[value] = kParameterVal;

            auto unsupported = [&](Operation *bodyOp, StringRef why) {
              bodyOp->emitOpError() << "in a tile fusion: " << why;
              errOccurred = true;
            };
            MojoValue result;
            for (Operation &bodyOp : body) {
              if (auto load = dyn_cast<TileLoadOp>(bodyOp)) {
                auto fieldIt = fieldFor.find(load.getTensor());
                if (load.getCoord() != index || fieldIt == fieldFor.end())
                  return unsupported(load, "a load must read a capture at "
                                           "the loop index");
                tileFor[load.getResult()] =
                    emitTileCopierLoad(declarations, fieldIt->second,
                                       captureFor[load.getTensor()]->rank(),
                                       kParameterVal, device);
                continue;
              }
              if (auto constant = dyn_cast<ConstantScalarOp>(bodyOp)) {
                std::optional<MojoValue> literal =
                    scalarConstantAttrToMojoLiteral(constant.getValue());
                if (!literal)
                  return unsupported(constant, "unsupported scalar type");
                scalarFor[constant.getResult()] = *literal;
                continue;
              }
              if (auto call = dyn_cast<CallElementwiseOp>(bodyOp)) {
                KernelDeclAdaptor ewAdaptor(
                    state.registry.lookupKernelBySymName(call.getCallee()));
                if (!ewAdaptor.isTileElementwise())
                  return unsupported(call, "the kernel has no TileTensor "
                                           "elementwise overload");
                SmallVector<MojoValue> inputs;
                // A constant operand is a comptime parameter of the
                // overload.
                SmallVector<MojoValue> scalarParams;
                for (Value in : call.getInputs()) {
                  if (auto scalarIt = scalarFor.find(in);
                      scalarIt != scalarFor.end()) {
                    // A bare literal would default to Float64.
                    scalarParams.push_back(MojoValue("scalar").equal(
                        scalarOfDType(kParameterDType)({scalarIt->second})));
                    continue;
                  }
                  auto it = tileFor.find(in);
                  if (it == tileFor.end())
                    return unsupported(call, "every elementwise operand must "
                                             "be a tile or a constant");
                  inputs.push_back(it->second);
                }
                FailureOr<MojoValue> expr = emitElementwiseCallExpr(
                    state, call, KernelFunctionKind::TileElementwise, inputs,
                    scalarParams);
                if (failed(expr)) {
                  errOccurred = true;
                  return;
                }
                tileFor[call.getOutputs().front()] = declarations.var(*expr);
                continue;
              }
              if (auto store = dyn_cast<TileStoreOp>(bodyOp)) {
                if (lane == TileFusionKind::Compute ||
                    store.getCoord() != index ||
                    store.getTensor() != storeTarget ||
                    !tileFor.count(store.getValue()))
                  return unsupported(store, "a store must write a tile to "
                                            "the output at the loop index");
                result = tileFor[store.getValue()];
                continue;
              }
              if (auto yieldOp = dyn_cast<YieldOp>(bodyOp)) {
                auto it = tileFor.find(yieldOp.getOperand(0));
                if (it == tileFor.end())
                  return unsupported(yieldOp, "must yield a tile");
                result = it->second;
                continue;
              }
              return unsupported(&bodyOp, "unsupported op");
            }
            if (errOccurred)
              return;

            if (isStore) {
              MojoValue outTile =
                  emitCaptureTileAt(declarations, fieldFor[storeTarget],
                                    captureFor[storeTarget]->rank(), device);
              MojoValue dstSpace = kParameterStoreCopierType.get(
                  TileTensorRef::kDstAddressSpace);
              MojoValue srcSpace = kParameterStoreCopierType.get(
                  TileTensorRef::kSrcAddressSpace);
              declarations.call(
                  kParameterStoreCopier.get("copy"), {},
                  {outTile.get(TileTensorRef::kAddressSpaceCast)[dstSpace](),
                   result.get(TileTensorRef::kAddressSpaceCast)[srcSpace]()});
              return;
            }
            declarations.returnsValue(result.rebind(
                kStructTileTensor[{kParameterDType, kParameterLayoutType,
                                   kComptimeMutAnyOrigin}]));
          });
    });
  }
  if (errOccurred)
    return failure();
  return name;
}

/// Instantiates the struct from each capture's spec and tile.
static MojoValue instantiateTileFusionStruct(EmitMojoState &state,
                                             const MojoValue &name,
                                             ArrayRef<TileCapture> captures) {
  SmallVector<MojoValue> comptimeArgs;
  SmallVector<MojoValue> instanceArgs;
  for (const TileCapture &cap : captures) {
    comptimeArgs.push_back(state.getTensorSpecFor(cap.tensor));
    instanceArgs.push_back(state.getMojoValueFor(cap.tensor));
  }
  return state.file->var(name[comptimeArgs](instanceArgs));
}

/// TODO(GEX-4340): Emits the tile fusion struct of an output declared with a
/// legacy tile trait and wraps it in a `_MoggLegacyTile*FusionTensor`
/// (LegacyTileMojoTraits.h). The struct is emitted even when nothing is fused,
/// because the kernel calls `store` or `compute` on every tile. Remove with the
/// legacy tile traits.
LogicalResult
TileCreateEpilogueOp::emitLegacyTileTraitEpilogue(EmitMojoState &state) {
  state.declare(kLegacyTileFusionDefs);
  MojoBuilder &builder = *state.file;
  ErrorOr<DType> dtypeOr = M::MO::fromMLIRType(getElementType());
  if (dtypeOr.isError())
    return emitOpError("failed to convert epilogue element type to Mojo");
  Block &body = getBody().front();
  FailureOr<unsigned> rank = fusedRegionRank(*this, getShape());
  if (failed(rank))
    return failure();
  bool isCompute = getLane() == TileFusionLane::Compute;

  // Body args are (value, index, captures...); capture 0 is the store target.
  SmallVector<TileCapture> captures;
  for (auto [i, cap] : llvm::enumerate(getCaptures())) {
    FailureOr<TileCapture> capture =
        makeTileCapture(*this, cap, body.getArgument(2 + i), i);
    if (failed(capture))
      return failure();
    captures.push_back(*capture);
  }
  FailureOr<MojoValue> name = emitTileFusionStruct(
      *this, state, isCompute ? TileFusionKind::Compute : TileFusionKind::Store,
      body, captures, /*index=*/body.getArgument(1),
      /*value=*/body.getArgument(0), /*storeTarget=*/body.getArgument(2),
      *dtypeOr, getDevice());
  if (failed(name))
    return failure();
  MojoValue fusion = instantiateTileFusionStruct(state, *name, captures);

  StringRef deviceLabel = getDevice();
  bool devicePassable = deviceLabel != kCPULabel;
  MojoValue dtypeParam = state.mlirDTypeToMojoType(*dtypeOr);
  MojoValue alignmentParam(static_cast<uint64_t>(
      M::Driver::getPreferredAlignment(deviceLabel.str())));
  MojoValue layoutVar =
      builder.var(rowMajorLayout(state.getMojoValueFor(getShape())));
  MojoValue layoutType = kFnTypeOf({layoutVar});
  MojoValue fusionType = kFnTypeOf({fusion});
  MojoValue wrapper;
  if (isCompute) {
    MojoValue baseTensor = emitBaseTensorFromBytes(
        state, dtypeParam, layoutVar, state.getMojoValueFor(getOutputPtr()));
    MojoValue basePtr = builder.var(TileTensorRef(baseTensor).unsafePtr());
    wrapper = MojoValue(kStructMoggLegacyTileTransformFusionTensor)[{
        dtypeParam, layoutType, alignmentParam, true, fusionType,
        devicePassable, !devicePassable}]({fusion, layoutVar, basePtr});
  } else {
    wrapper = MojoValue(kStructMoggLegacyTileStoreFusionTensor)[{
        dtypeParam, layoutType, alignmentParam, fusionType, devicePassable,
        !devicePassable}]({fusion, layoutVar});
  }
  state.setMojoValueFor(getTensor(), builder.var(wrapper));
  return success();
}

LogicalResult TileCreateEpilogueOp::emitMojo(EmitMojoState &state) {
  // TODO(GEX-4340): the legacy tile traits are the only tile epilogue form
  // until GEX-4467.
  return emitLegacyTileTraitEpilogue(state);
}

/// The tile elementwise function of `opName`'s kernel on `device`. Errors are
/// reported on `op`.
static FailureOr<MojoValue> tileFnOf(Operation *op, EmitMojoState &state,
                                     DeviceRefAttr device, StringRef opName) {
  if (!state.registry.containsKernel(opName))
    return op->emitOpError("in a tile fusion: no kernel for ") << opName;
  ErrorOr<KernelDeclOp> decl = state.registry.getResolvedKernel(opName, device);
  if (decl.isError())
    return op->emitOpError(decl.getError());
  KernelDeclAdaptor adaptor(*decl);
  if (!adaptor.isTileElementwise())
    return op->emitOpError("in a tile fusion: ")
           << opName << " has no TileTensor elementwise overload";
  return MojoValue(adaptor.tileElementwiseFunction->fullyResolvedName.strref());
}

/// The element dtype of a tile operand or result, if it has one.
static std::optional<DType> tileDtypeOf(Value value) {
  auto typed = dyn_cast<ElementTypeInterface>(value.getType());
  if (!typed)
    return std::nullopt;
  ErrorOr<DType> dtype = M::MO::fromMLIRType(typed.getElementType());
  if (dtype.isError())
    return std::nullopt;
  return *dtype;
}

/// Declares the `TileCompute` function for a standalone body and returns its
/// name. It sets `scratchDtypes` to the dtype of each of its scratch tiles, and
/// `storedSlot` to the slot that holds the result, which the loop stores. It
/// names each tile by slot: `tile0` is `dst`, `tile1` to `tileN` are the staged
/// operands in capture order, and later slots are scratch tiles. Each slot has
/// one dtype: `dst`'s, its operand's, or, for a scratch tile, the dtype it was
/// made for.
///
/// A tile op without a destination writes its result into its first tile
/// operand's slot, so it computes in that dtype, and a comparison leaves a 0/1
/// mask in the dtype it compared in. An operand in another dtype is converted
/// into a free slot first, and an operand that a later op still reads is
/// copied into a free slot first. An op with a destination (`mo.cast`) writes
/// a free slot of its result's dtype. A cast to `bool` writes a mask slot: the
/// target's layout plugin sets the dtype of a mask of the operand's tiles
/// (`MaskDType`) and fills the slot with `x != 0` (`fill_mask`).
static FailureOr<MojoValue>
emitTileComputeFusion(Operation *op, EmitMojoState &state, Block &body,
                      ArrayRef<TileCapture> inputs, Value index,
                      Value storeTarget, DType dtype, DeviceRefAttr device,
                      SmallVectorImpl<MojoValue> &scratchDtypes,
                      unsigned &storedSlot) {
  // Every load of a capture reads the same staged slot, so a load stands for
  // its capture.
  auto keyOf = [](Value value) -> Value {
    if (auto load = value.getDefiningOp<TileLoadOp>())
      return load.getTensor();
    return value;
  };
  DenseMap<Value, unsigned> lastUse;
  for (auto [opIndex, bodyOp] : llvm::enumerate(body))
    for (Value operand : bodyOp.getOperands())
      lastUse[keyOf(operand)] = opIndex;
  // The loop reads the stored tile after the body has run.
  for (auto store : body.getOps<TileStoreOp>())
    lastUse[keyOf(store.getValue())] = body.getOperations().size();
  auto usedFrom = [&](Value key, unsigned opIndex) {
    auto it = lastUse.find(key);
    return it != lastUse.end() && it->second >= opIndex;
  };

  // A slot's dtype. A mask slot holds a mask of `dtype` tiles, in the dtype
  // that the target's layout plugin gives such a mask.
  struct SlotDType {
    DType dtype;
    bool mask;
    SlotDType(DType dtype, bool mask = false) : dtype(dtype), mask(mask) {}
    bool operator==(const SlotDType &other) const {
      return dtype == other.dtype && mask == other.mask;
    }
    bool operator!=(const SlotDType &other) const { return !(*this == other); }
  };
  // The device's layout plugin: the one for the target that its driver plugin
  // names, or the default plugin when the driver names none.
  StringRef mojoTarget = state.getMojoTargetFor(device);
  MojoValue layoutPlugin(kStructDefaultLayoutPlugin);
  if (!mojoTarget.empty()) {
    MojoValue target = MojoValue(mojoTarget)().get("_mlir_value");
    layoutPlugin = MojoValue(kComptimeLayoutPluginForTarget)[target];
  }
  auto spellDtype = [&](SlotDType slotDtype) {
    MojoValue spelled = state.mlirDTypeToMojoType(slotDtype.dtype);
    return slotDtype.mask ? layoutPlugin.get("MaskDType")[spelled] : spelled;
  };
  SmallVector<Value> slotHolds(1 + inputs.size());
  SmallVector<SlotDType> slotDtypes(1 + inputs.size(), dtype);
  DenseMap<Value, unsigned> slotOf;
  DenseSet<Value> captureArgs;
  for (auto [inputIndex, cap] : llvm::enumerate(inputs)) {
    slotHolds[inputIndex + 1] = cap.arg;
    slotDtypes[inputIndex + 1] = cap.dtype;
    slotOf[cap.arg] = inputIndex + 1;
    captureArgs.insert(cap.arg);
  }
  // Slot 0 is `dst`. The body binds `tile0` only when a statement uses it.
  bool dstNamed = false;
  auto slotName = [&](unsigned slot) {
    dstNamed |= slot == 0;
    return MojoValue("tile" + std::to_string(slot));
  };
  // A slot of dtype `want`, outside `taken`, that no op from `opIndex` on
  // reads, so not an operand of op `opIndex`; a new scratch tile otherwise.
  auto freeSlot = [&](unsigned opIndex, SlotDType want,
                      ArrayRef<unsigned> taken) -> unsigned {
    for (auto [slot, held] : llvm::enumerate(slotHolds))
      if (slotDtypes[slot] == want && !llvm::is_contained(taken, slot) &&
          (!held || !usedFrom(held, opIndex)))
        return slot;
    slotHolds.push_back(Value());
    slotDtypes.push_back(want);
    return slotHolds.size() - 1;
  };

  // The body's statements, each written into the body when it is declared.
  SmallVector<std::function<void(MojoBuilder &)>> statements;
  auto addStatement = [&](MojoValue statement) {
    statements.push_back(
        [statement](MojoBuilder &builder) { builder.verbatim(statement); });
  };
  // A copy or a conversion is a `Cast`, a tile op that each target implements
  // for its own tiles.
  std::optional<MojoValue> castFn;
  auto copyStatement = [&](unsigned to, unsigned from) -> FailureOr<MojoValue> {
    if (!castFn) {
      FailureOr<MojoValue> fn =
          tileFnOf(op, state, device, MO::CastOp::getOperationName());
      if (failed(fn))
        return failure();
      castFn = *fn;
    }
    return MojoValue("_ = " + (*castFn)({slotName(to), slotName(from)}).text);
  };
  auto emitCopy = [&](unsigned to, unsigned from) -> LogicalResult {
    FailureOr<MojoValue> copy = copyStatement(to, from);
    if (failed(copy))
      return failure();
    addStatement(*copy);
    return success();
  };
  // An op's tile arguments. A mask slot and a slot of the mask's own dtype
  // differ only when the target's `MaskDType` changes that dtype. The emitter
  // can't tell, so the body checks `sameDtypes`: when they hold, the op takes
  // `uncopiedArgs`; otherwise it runs `maskCopies` and takes `args`.
  struct OpArgs {
    SmallVector<MojoValue> args;
    SmallVector<MojoValue> uncopiedArgs;
    SmallVector<MojoValue> maskCopies;
    SmallVector<std::string> sameDtypes;
  };
  // The arguments of an op that writes `target` and reads `operands`. Its
  // copies and conversions take slots from `takeFreeSlot`. An op that fills no
  // destination reads each operand in `target`'s dtype, so a mask compared in
  // another dtype converts; 0 and 1 convert exactly.
  auto stageArgs = [&](unsigned target, ArrayRef<Value> operands,
                       bool takesDestination,
                       llvm::function_ref<unsigned(SlotDType)> takeFreeSlot)
      -> FailureOr<OpArgs> {
    OpArgs staged;
    staged.args.push_back(slotName(target));
    staged.uncopiedArgs.push_back(slotName(target));
    for (Value key : operands) {
      unsigned slot = slotOf[key];
      if (!takesDestination && slotDtypes[slot] != slotDtypes[target]) {
        unsigned converted = takeFreeSlot(slotDtypes[target]);
        if (slotDtypes[slot].dtype == slotDtypes[target].dtype) {
          FailureOr<MojoValue> copy = copyStatement(converted, slot);
          if (failed(copy))
            return failure();
          staged.maskCopies.push_back(*copy);
          std::string same = spellDtype(slotDtypes[slot]).text +
                             " == " + spellDtype(slotDtypes[target]).text;
          if (!llvm::is_contained(staged.sameDtypes, same))
            staged.sameDtypes.push_back(same);
          staged.uncopiedArgs.push_back(slotName(slot).rebind(
              MojoValue("type_of(" + slotName(target).text + ")")));
          staged.args.push_back(slotName(converted));
          continue;
        }
        if (failed(emitCopy(converted, slot)))
          return failure();
        slot = converted;
      }
      staged.args.push_back(slotName(slot));
      staged.uncopiedArgs.push_back(slotName(slot));
    }
    return staged;
  };
  // Writes `call` on `staged`, under a `comptime if` that skips its mask
  // copies when the body does not need them.
  auto emitCall = [&](CallElementwiseOp call, const OpArgs &staged,
                      ArrayRef<MojoValue> scalarParams) -> LogicalResult {
    auto callStatement =
        [&](ArrayRef<MojoValue> callArgs) -> FailureOr<MojoValue> {
      FailureOr<MojoValue> expr = emitElementwiseCallExpr(
          state, call, KernelFunctionKind::TileElementwise, callArgs,
          scalarParams);
      if (failed(expr))
        return failure();
      return MojoValue("_ = " + expr->text);
    };
    FailureOr<MojoValue> copied = callStatement(staged.args);
    if (failed(copied))
      return failure();
    if (staged.maskCopies.empty()) {
      addStatement(*copied);
      return success();
    }
    FailureOr<MojoValue> uncopied = callStatement(staged.uncopiedArgs);
    if (failed(uncopied))
      return failure();
    statements.push_back([same =
                              MojoValue(llvm::join(staged.sameDtypes, " and ")),
                          uncopied = *uncopied, maskCopies = staged.maskCopies,
                          copied = *copied](MojoBuilder &builder) {
      builder.if_(same, [&] { builder.verbatim(uncopied); }, /*comptime=*/true);
      builder.else_([&] {
        for (const MojoValue &copy : maskCopies)
          builder.verbatim(copy);
        builder.verbatim(copied);
      });
    });
    return success();
  };
  DenseMap<Value, MojoValue> scalarFor;
  std::optional<unsigned> resultSlot;
  for (auto [opIndex, bodyOp] : llvm::enumerate(body)) {
    if (auto load = dyn_cast<TileLoadOp>(bodyOp)) {
      if (load.getCoord() != index || !captureArgs.contains(load.getTensor()))
        return load.emitOpError(
            "in a tile fusion: a load must read a capture at the loop index");
      continue;
    }
    if (auto constant = dyn_cast<ConstantScalarOp>(bodyOp)) {
      std::optional<MojoValue> literal =
          scalarConstantAttrToMojoLiteral(constant.getValue());
      ErrorOr<DType> constDtype = M::MO::fromMLIRType(
          getElementTypeOrSelf(constant.getValue().getType()));
      if (!literal || constDtype.isError())
        return constant.emitOpError(
            "in a tile fusion: unsupported scalar type");
      // Spelled at its use, in the op's dtype: a `bool` constant can meet a
      // mask held in another dtype. So `true` is 1 here, not the -1 that
      // `scalarConstantAttrToMojoLiteral` gives a sign-extended `i1`.
      if (*constDtype == DType::kBool)
        literal =
            MojoValue(int(*MO::tryGetConstantInt(constant.getValue()) != 0));
      scalarFor[constant.getResult()] = *literal;
      continue;
    }
    if (auto call = dyn_cast<CallElementwiseOp>(bodyOp)) {
      KernelDeclAdaptor ewAdaptor(
          state.registry.lookupKernelBySymName(call.getCallee()));
      if (!ewAdaptor.isTileElementwise())
        return call.emitOpError("in a tile fusion: the kernel has no "
                                "TileTensor elementwise overload");
      // One tile argument more than the op's operands is a destination to
      // fill (`mo.cast`).
      bool takesDestination =
          ewAdaptor.tileElementwiseFunction->inputArguments.size() ==
          call.getInputs().size() + 1;
      // A tile scalar overload computes `tile <op> scalar`, so a constant can
      // come before a tile operand only when the op is commutative.
      std::optional<mlir::RegisteredOperationName> moOp =
          mlir::RegisteredOperationName::lookup(call.getMoOpName(),
                                                call.getContext());
      bool commutative = moOp && moOp->hasTrait<mlir::OpTrait::IsCommutative>();
      SmallVector<Value> tileKeys;
      SmallVector<MojoValue> scalarLiterals;
      Value firstTileOperand;
      for (Value in : call.getInputs()) {
        if (auto it = scalarFor.find(in); it != scalarFor.end()) {
          scalarLiterals.push_back(it->second);
          continue;
        }
        if (!scalarLiterals.empty() && !commutative)
          return call.emitOpError("in a tile fusion: a constant before a tile "
                                  "operand needs a commutative op");
        Value key = keyOf(in);
        if (!slotOf.count(key))
          return call.emitOpError("in a tile fusion: every elementwise operand "
                                  "must be a tile or a constant");
        if (!firstTileOperand)
          firstTileOperand = in;
        tileKeys.push_back(key);
      }
      if (tileKeys.empty())
        return call.emitOpError(
            "in a tile fusion: an elementwise op needs a tile operand");
      // An op that fills no destination leaves its result in its first tile
      // operand's slot, so the result must keep that operand's dtype, or be
      // the `bool` of a comparison, which the slot holds as 0 and 1.
      std::optional<DType> resultDtype = tileDtypeOf(call.getOutputs().front());
      if (!resultDtype)
        return call.emitOpError("in a tile fusion: unsupported result dtype");
      if (!takesDestination && *resultDtype != DType::kBool &&
          resultDtype != tileDtypeOf(firstTileOperand))
        return call.emitOpError("in a tile fusion: an op without a destination "
                                "must keep its operand's dtype or give a bool");
      // The op computes in its first tile operand's dtype, and a scalar takes
      // it too. A bare literal would default to Float64.
      MojoValue opDtype = spellDtype(slotDtypes[slotOf[tileKeys.front()]]);
      SmallVector<MojoValue> scalarParams;
      for (const MojoValue &literal : scalarLiterals)
        scalarParams.push_back(
            MojoValue("scalar").equal(scalarOfDType(opDtype)({literal})));

      // The slots that this op's copies and conversions take.
      SmallVector<unsigned> taken;
      auto takeFreeSlot = [&](SlotDType want) {
        taken.push_back(freeSlot(opIndex, want, taken));
        return taken.back();
      };
      // The dtype of the destination that the op fills. A `bool` result goes
      // to a mask slot of the operand's dtype. A cast to `bool` fills it with
      // the plugin's `fill_mask`, unless its operand is in a mask slot
      // already; any other op fills it itself.
      std::optional<SlotDType> destDtype;
      bool toMask = false;
      if (takesDestination) {
        SlotDType from = slotDtypes[slotOf[tileKeys.front()]];
        toMask = *resultDtype == DType::kBool && !from.mask &&
                 call.getMoOpName() == MO::CastOp::getOperationName();
        destDtype = *resultDtype == DType::kBool
                        ? SlotDType(from.dtype, /*mask=*/true)
                        : SlotDType(*resultDtype);
      }
      unsigned target;
      if (destDtype) {
        target = takeFreeSlot(*destDtype);
      } else {
        target = slotOf[tileKeys.front()];
        if (usedFrom(tileKeys.front(), opIndex + 1) ||
            llvm::is_contained(ArrayRef(tileKeys).drop_front(),
                               tileKeys.front())) {
          unsigned copy = takeFreeSlot(slotDtypes[target]);
          if (failed(emitCopy(copy, target)))
            return failure();
          target = copy;
        }
        tileKeys.erase(tileKeys.begin());
      }
      FailureOr<OpArgs> staged =
          stageArgs(target, tileKeys, takesDestination, takeFreeSlot);
      if (failed(staged))
        return failure();
      if (toMask)
        addStatement(layoutPlugin.get("fill_mask")[opDtype](staged->args));
      else if (failed(emitCall(call, *staged, scalarParams)))
        return failure();
      Value result = call.getOutputs().front();
      slotHolds[target] = result;
      slotOf[result] = target;
      continue;
    }
    if (auto store = dyn_cast<TileStoreOp>(bodyOp)) {
      Value key = keyOf(store.getValue());
      if (store.getCoord() != index || store.getTensor() != storeTarget ||
          !slotOf.count(key))
        return store.emitOpError("in a tile fusion: a store must write a tile "
                                 "to the output at the loop index");
      resultSlot = slotOf[key];
      continue;
    }
    if (isa<YieldOp>(bodyOp))
      continue;
    return bodyOp.emitOpError("in a tile fusion: unsupported op");
  }
  if (!resultSlot)
    return op->emitOpError("in a tile fusion: the body must store its result");
  // The loop stores the result from its slot. A result in another dtype than
  // `dst`'s converts as it is copied into `dst`.
  storedSlot = *resultSlot;
  if (slotDtypes[storedSlot] != dtype) {
    if (failed(emitCopy(0, storedSlot)))
      return failure();
    storedSlot = 0;
  }
  for (SlotDType scratchDtype :
       ArrayRef(slotDtypes).drop_front(1 + inputs.size()))
    scratchDtypes.push_back(spellDtype(scratchDtype));

  // One concrete tile type for each dtype: the tile ops need it (a scalar
  // operand's dtype must match its tile's), and the aliasing rule needs
  // `MutAnyOrigin` to pass one slot's view twice. `dst`'s dtype is `Tile`;
  // another is `Tile_<dtype>`, or `Tile_mask_<dtype>` for a mask slot.
  auto tileAlias = [&](SlotDType tileDtype) -> std::string {
    if (tileDtype == dtype)
      return "Tile";
    std::string spelled = state.mlirDTypeToMojoType(tileDtype.dtype).text;
    return (tileDtype.mask ? "Tile_mask_" : "Tile_") +
           spelled.substr(spelled.rfind('.') + 1);
  };
  auto tileType = [&](StringRef spelledDtype) {
    return llvm::formatv("{0}[{1}, type_of(dst)._LayoutType, {2}, "
                         "Engine=type_of(dst)._Engine, "
                         "address_space=type_of(dst).address_space]",
                         kStructTileTensor.text, spelledDtype,
                         kComptimeMutAnyOrigin.text)
        .str();
  };
  SmallVector<SlotDType> otherDtypes;
  for (SlotDType slotDtype : slotDtypes)
    if (slotDtype != dtype && !llvm::is_contained(otherDtypes, slotDtype))
      otherDtypes.push_back(slotDtype);

  MojoBuilder &declarations = state.file.declarations();
  MojoValue name =
      declarations.newVar(declarations.getIdentifier("tile_fusion"));
  auto declarationScope = state.file.enterDeclarations();
  declarations.def(
      name,
      {NamedMojoDef::asVerbatim(kParameterOutDType, kStructDType),
       NamedMojoDef::asVerbatim("//"),
       NamedMojoDef::asVerbatim("*StagedTypes", kTraitTileTensorLike)},
      {NamedMojoDef::asVerbatim("index", kStructCoord),
       NamedMojoDef::asVerbatim(
           kParameterDst, MojoValue(llvm::formatv("{0}[mut=True, {1}, ...]",
                                                  kStructTileTensor.text,
                                                  kParameterOutDType.text)
                                        .str())),
       NamedMojoDef::asVerbatim("operands", MojoValue("Tuple[*StagedTypes]"))},
      /*returnType=*/std::nullopt, /*exported=*/false, /*raises=*/false,
      /*isAlwaysInline=*/true, [&](const FunctionBody &) {
        declarations.verbatim(
            MojoValue("comptime Tile = " +
                      tileType(state.mlirDTypeToMojoType(dtype).text)));
        for (SlotDType otherDtype : otherDtypes)
          declarations.verbatim(MojoValue(
              llvm::formatv("comptime {0} = {1}", tileAlias(otherDtype),
                            tileType(spellDtype(otherDtype).text))
                  .str()));
        if (dstNamed)
          declarations.verbatim(MojoValue("var tile0 = rebind[Tile](dst)"));
        for (unsigned slot = 1; slot < slotHolds.size(); ++slot)
          declarations.verbatim(
              MojoValue(llvm::formatv("var {0} = rebind[{1}](operands[{2}])",
                                      slotName(slot).text,
                                      tileAlias(slotDtypes[slot]), slot - 1)
                            .str()));
        for (auto &statement : statements)
          statement(declarations);
      });
  return name;
}

/// Runs a standalone elementwise body with `foreach_fusion_tile`, which stages
/// each operand tile, calls the generated `TileCompute` function and stores
/// the tile that holds the result.
LogicalResult CallForeachTileOp::emitMojo(EmitMojoState &state) {
  Block &body = getBody().front();
  ValueRange capturing = getCapturing();
  auto storeArg = dyn_cast<BlockArgument>(
      (*body.getOps<TileStoreOp>().begin()).getTensor());
  // Body args are (captures..., index); the verifier checked the one store.
  Value output = capturing[storeArg.getArgNumber()];
  FailureOr<TileCapture> outCapture =
      makeTileCapture(*this, output, storeArg, /*idx=*/0);
  if (failed(outCapture))
    return failure();

  SmallVector<TileCapture> inputs;
  for (auto [i, cap] : llvm::enumerate(capturing)) {
    if (i == storeArg.getArgNumber())
      continue;
    FailureOr<TileCapture> input =
        makeTileCapture(*this, cap, body.getArgument(i), inputs.size());
    if (failed(input))
      return failure();
    inputs.push_back(*input);
  }

  DeviceRefAttr device =
      DeviceRefAttr::get((*this)->getContext(), getDevice(), 0);
  SmallVector<MojoValue> scratchDtypes;
  unsigned storedSlot = 0;
  FailureOr<MojoValue> expr = emitTileComputeFusion(
      *this, state, body, inputs, /*index=*/body.getArguments().back(),
      /*storeTarget=*/storeArg, outCapture->dtype, device, scratchDtypes,
      storedSlot);
  if (failed(expr))
    return failure();
  MojoBuilder &builder = *state.file;
  // Generated tensors are already `TileTensor`s.
  auto tileOf = [&](Value tensor) { return state.getMojoValueFor(tensor); };
  SmallVector<MojoValue> loopArgs{tileOf(output)};
  for (const TileCapture &cap : inputs)
    loopArgs.push_back(tileOf(cap.tensor));
  loopArgs.push_back(
      kParameterForeachCtx.equal(state.getMojoValueFor(getContext())));

  auto loopDecl = state.registry.lookupPrimitive(kMoggForeachTileRegistration);
  ASSERT_STREAM(loopDecl,
                "Primitive not found for " << kMoggForeachTileRegistration);
  SmallVector<MojoValue> loopParams{*expr};
  if (!scratchDtypes.empty())
    loopParams.push_back(kParameterScratchDTypes.equal(
        MojoValue(kStructParameterListOf)[scratchDtypes]({})));
  if (storedSlot != 0)
    loopParams.push_back(kParameterResultSlot.equal(
        MojoValue(static_cast<int64_t>(storedSlot))));
  builder.call(primitiveMojoName(loopDecl), loopParams, loopArgs);
  return success();
}

/// Copies a view the device cannot read in place into its output through the
/// registered `view_copy_impl` primitive, which reads the view through the
/// source tensor's strides:
///
///   view_copy_impl(<$output>, <$input>, <$context>)
LogicalResult CallViewCopyOp::emitMojo(EmitMojoState &state) {
  auto viewCopyPrimDecl =
      state.registry.lookupPrimitive(kMoggViewCopyRegistration);
  ASSERT_STREAM(viewCopyPrimDecl,
                "Primitive not found for " << kMoggViewCopyRegistration);

  // A `TileTensor` does not carry its alignment, so each comes from the spec
  // tracked for that tensor.
  auto inferParam = [&](StringRef paramName) -> ErrorOr<MojoValue> {
    if (paramName == "z_alignment")
      return state.getTensorSpecFor(getOutput()).get(kParameterAlignment);
    if (paramName == "x_alignment")
      return state.getTensorSpecFor(getInput()).get(kParameterAlignment);
    return state.inferDefaultKernelParamValue(*this, paramName);
  };
  auto maybeParams = inferKernelParameters(viewCopyPrimDecl, inferParam);
  if (maybeParams.isError())
    return emitOpError() << "Failed to infer all the view-copy parameters: "
                         << maybeParams.takeError();

  state.file->call(MojoValue(primitiveMojoName(viewCopyPrimDecl)),
                   maybeParams->functionParameters,
                   {state.getMojoValueFor(getOutput()),
                    state.getMojoValueFor(getInput()),
                    state.getMojoValueFor(getContext())});
  state.genAllKeepAliveStatements();
  return success();
}

LogicalResult TensorCreateEpilogueOp::emitMojo(EmitMojoState &state) {
  // Emit the output-store fusion functor + `_MoggOutputStoreFusionTensor`
  // wrapper for a MOGG-ABI fused output; `__call__` recursively lowers this
  // op's epilogue body (as `emitMojoMOGGABI` walks a stub body).
  if (getCaptures().empty())
    return emitOpError(
        "requires at least one (store-target) capture to fuse into");

  // Emit the shared trait + wrapper definitions (`OutputStoreFusion` /
  // `_MoggOutputStoreFusionTensor`) once, exactly as the MOGG-ABI store path.
  state.declare(kOutputStoreFusionDefinitions);

  // The epilogue's output dtype, to rebind the inbound `value` (typed by the
  // trait method's abstract `dtype`). Capture dtypes come from their defining
  // ops (see `collectFusedCaptureInfos`).
  ErrorOr<DType> dtypeOr = M::MO::fromMLIRType(getElementType());
  if (dtypeOr.isError())
    return emitOpError("failed to convert epilogue element type to Mojo");
  MojoValue dtypeParam = state.mlirDTypeToMojoType(*dtypeOr);

  // The dtype the kernel hands in, which after a dtype-changing epilogue
  // fusion (`mo.cast`) is not the output dtype; rebinding to `dtypeParam` would
  // emit `rebind[SIMD[si32, w]](SIMD[f32, w])`, which Mojo rejects.
  ErrorOr<DType> inDtypeOr = M::MO::fromMLIRType(
      cast<SimdType>(getBody().getArgument(0).getType()).getElementType());
  if (inDtypeOr.isError())
    return emitOpError("failed to convert epilogue input type to Mojo");
  MojoValue inputDtypeParam = state.mlirDTypeToMojoType(*inDtypeOr);

  // One `LayoutType` param and (ptr, layout) field pair per capture: the store
  // target, plus one per extra input of a fused binary elementwise op.
  FailureOr<SmallVector<FusedCaptureInfo>> captureInfosOr =
      collectFusedCaptureInfos(state, *this, getCaptures());
  if (failed(captureInfosOr))
    return failure();
  SmallVector<FusedCaptureInfo> captureInfos = *captureInfosOr;

  // `MAPToMOGG` builds a yield-terminated body exactly for a compute lambda;
  // `compute` is `store` plus a return.
  bool isCompute = isa<YieldOp>(getBody().front().back());

  // A `_LegacyComputeOutput` slot (`Some[Output & Fused &
  // _LegacyComputeOutput]`) gets a compute lambda only when `MAPToMOGG` could
  // build one, which it marks by yielding. Otherwise (a cast or reshape) the
  // slot is downgraded to a store fusion.
  bool isComputeOutputSlot =
      getContract() &&
      bitEnumContainsAny(getContract()->getAccess(),
                         MOGG::TensorArgAccessKind::legacy_compute);

  // A trait-ABI fused output (`Some[Output & Fused & StoreAccess]`, `$contract`
  // stamped at MAP lowering), or a downgraded compute-output slot, wants the
  // inline `OutputStoreFusion` functor shape (Coord `__call__`, `width: Int`)
  // in `_MoggOutputStoreFusionTensor`.
  bool wrapStore =
      (getContract() && bitEnumContainsAny(getContract()->getAccess(),
                                           MOGG::TensorArgAccessKind::store)) ||
      (isComputeOutputSlot && !isCompute);
  const FusionLambdaInfo traitStoreLane = {
      /*structName=*/"OutputStoreFunctor",
      /*traitName=*/"OutputStoreFusion",
      /*methodName=*/"__call__",
      /*takesValue=*/true,
  };

  // A compute-output slot that got a compute lambda wants the functor in the
  // inline `LegacyComputeFusion` shape (Coord `__call__` RETURNING the computed
  // value) wrapped in `_MoggLegacyComputeTensor`, which also holds the real
  // output buffer for the kernel's own store.
  bool wrapLegacyCompute = isComputeOutputSlot && isCompute;
  if (!wrapStore && !wrapLegacyCompute)
    return emitOpError("expected a fused trait argument contract");
  const FusionLambdaInfo traitLegacyComputeLane = {
      /*structName=*/"LegacyComputeFunctor",
      /*traitName=*/"LegacyComputeFusion",
      /*methodName=*/"__call__",
      /*takesValue=*/true,
  };
  if (wrapLegacyCompute)
    state.declare(kLegacyComputeFusionDefinitions);

  // Inner-dynamic store-index reshapes carry their runtime from/to shapes as
  // trailing shape captures: each `!mogg.shape` Coord is passed whole, and
  // the functor's field carries its static/dynamic split as its own type.
  SmallVector<MojoValue> shapeCaptureTypes;
  SmallVector<MojoValue> shapeCaptureArgs;
  for (Value shapeCap : getShapeCaptures()) {
    FailureOr<MojoValue> typeOr = fusedRegionShapeCoordType(*this, shapeCap);
    if (failed(typeOr))
      return failure();
    shapeCaptureTypes.push_back(*typeOr);
    shapeCaptureArgs.push_back(state.getMojoValueFor(shapeCap));
  }

  FailureOr<MojoValue> functorOr = emitMapFusionFunctor(
      state, getBody(), captureInfos,
      wrapLegacyCompute ? traitLegacyComputeLane : traitStoreLane,
      inputDtypeParam, shapeCaptureTypes, shapeCaptureArgs);
  if (failed(functorOr))
    return failure();
  MojoValue functorInstance = *functorOr;

  if (wrapLegacyCompute) {
    // Wrap the compute functor in `_MoggLegacyComputeTensor`, which also
    // holds the real output buffer (`$outputPtr`): the wrapper stores the
    // computed value through it. Sourced from this op's own device/shape.
    StringRef deviceLabel = getDevice();
    bool devicePassable = deviceLabel != kCPULabel;
    MojoValue alignmentParam(static_cast<uint64_t>(
        M::Driver::getPreferredAlignment(deviceLabel.str())));
    FailureOr<unsigned> baseRankT = fusedRegionRank(*this, getShape());
    if (failed(baseRankT))
      return failure();
    MojoValue layoutVar =
        state.file->var(rowMajorLayout(state.getMojoValueFor(getShape())));
    MojoValue baseTensor = emitBaseTensorFromBytes(
        state, dtypeParam, layoutVar, state.getMojoValueFor(getOutputPtr()));
    MojoValue basePtr = state.file->var(TileTensorRef(baseTensor).unsafePtr());
    MojoValue wrapper = kStructMoggLegacyComputeTensor[{
        dtypeParam, kFnTypeOf({layoutVar}), alignmentParam, true,
        kFnTypeOf({functorInstance}), devicePassable, !devicePassable}](
        {functorInstance, layoutVar, basePtr});
    state.setMojoValueFor(getTensor(), state.file->var(wrapper));
    return success();
  }

  // The functor owns its store to the captured target.
  StringRef deviceLabel = getDevice();
  bool devicePassable = deviceLabel != kCPULabel;
  MojoValue alignmentParam(static_cast<uint64_t>(
      M::Driver::getPreferredAlignment(deviceLabel.str())));
  MojoValue layoutVar =
      state.file->var(rowMajorLayout(state.getMojoValueFor(getShape())));
  // The wrapper's dtype is what the KERNEL stores (the value it hands to
  // `store`), i.e. the computed dtype -- a dtype-changing epilogue casts to
  // the real output dtype inside the functor's own store to its capture.
  MojoValue wrapper = kStructMoggOutputStoreFusionTensor[{
      inputDtypeParam, kFnTypeOf({layoutVar}), alignmentParam,
      kFnTypeOf({functorInstance}), devicePassable, !devicePassable,
      isComputeOutputSlot}]({functorInstance, layoutVar});
  state.setMojoValueFor(getTensor(), state.file->var(wrapper));
  return success();
}

LogicalResult TensorCreatePrologueOp::emitMojo(EmitMojoState &state) {
  // Emit the input-load fusion functor, the load-side sibling of
  // `TensorCreateEpilogueOp::emitMojo`: the tensor never materializes, and the
  // functor returns the loaded value, rebound to the method's generic dtype.
  // Captures are optional; a fused constant producer has none.
  //
  // The consumer (`Some[Input & Fused & LoadAccess]`, `$contract` stamped at
  // MAP lowering) takes the inline `InputLoadFusion` shape (Coord `__call__`),
  // wrapped in `_MoggInputLoadFusionTensor`.

  // The dtype the kernel reads; capture dtypes come from their defining ops.
  ErrorOr<DType> dtypeOr = M::MO::fromMLIRType(getElementType());
  if (dtypeOr.isError())
    return emitOpError("failed to convert prologue element type to Mojo");
  MojoValue dtypeParam = state.mlirDTypeToMojoType(*dtypeOr);

  // One `LayoutType` param and (ptr, layout) field pair per capture (a fused
  // binary producer captures both inputs).
  FailureOr<SmallVector<FusedCaptureInfo>> captureInfosOr =
      collectFusedCaptureInfos(state, *this, getCaptures());
  if (failed(captureInfosOr))
    return failure();
  SmallVector<FusedCaptureInfo> captureInfos = *captureInfosOr;

  if (!getContract())
    return emitOpError("expected a fused trait argument contract");

  const FusionLambdaInfo traitLoadLane = {
      /*structName=*/"InputLoadFunctor",
      /*traitName=*/"InputLoadFusion",
      /*methodName=*/"__call__",
      /*takesValue=*/false,
  };

  // The wrapper's inline `InputLoadFusion` trait must be defined before the
  // functor that conforms to it.
  state.declare(kInputLoadFusionDefinitions);

  // Inner-dynamic load-index reshapes carry runtime shapes as trailing shape
  // captures, as in the epilogue: each `!mogg.shape` Coord is passed whole.
  SmallVector<MojoValue> shapeCaptureTypes;
  SmallVector<MojoValue> shapeCaptureArgs;
  for (Value shapeCap : getShapeCaptures()) {
    FailureOr<MojoValue> typeOr = fusedRegionShapeCoordType(*this, shapeCap);
    if (failed(typeOr))
      return failure();
    shapeCaptureTypes.push_back(*typeOr);
    shapeCaptureArgs.push_back(state.getMojoValueFor(shapeCap));
  }

  FailureOr<MojoValue> functorOr = emitMapFusionFunctor(
      state, getBody(), captureInfos, traitLoadLane,
      /*valueDtype=*/dtypeParam, shapeCaptureTypes, shapeCaptureArgs);
  if (failed(functorOr))
    return failure();
  MojoValue functorInstance = *functorOr;

  MojoValue layoutVar =
      state.file->var(rowMajorLayout(state.getMojoValueFor(getShape())));
  MojoValue alignmentParam(static_cast<uint64_t>(
      M::Driver::getPreferredAlignment(getDevice().str())));

  // On CPU the host proxy runs the load (`_access_enabled`); on GPU the
  // projected `device_type` does, so the host proxy disables it.
  StringRef deviceLabel = getDevice();
  bool devicePassable = deviceLabel != kCPULabel;
  MojoValue wrapper = kStructMoggInputLoadFusionTensor[{
      dtypeParam, kFnTypeOf({layoutVar}), alignmentParam,
      kFnTypeOf({functorInstance}), devicePassable, !devicePassable}](
      {functorInstance, layoutVar});
  state.setMojoValueFor(getTensor(), state.file->var(wrapper));
  return success();
}

// Collects the distinct MO dtypes touched anywhere in `body` as a
// `StaticTuple[DType, N]` MojoValue for `get_simd_width_for_dtypes`.
static FailureOr<MojoValue> collectDtypesTuple(EmitMojoState &state,
                                               Region &body) {
  llvm::SmallSetVector<DType, 4> dtypes;
  body.walk([&](Operation *op) {
    for (Type t :
         llvm::concat<Type>(op->getOperandTypes(), op->getResultTypes())) {
      auto element = dyn_cast<ElementTypeInterface>(t);
      if (!element)
        continue;
      ErrorOr<DType> dtypeOr = M::MO::fromMLIRType(element.getElementType());
      ASSERT_STREAM(!dtypeOr.isError(), "verified element type " << t);
      dtypes.insert(*dtypeOr);
    }
  });
  if (dtypes.empty())
    return failure();

  SmallVector<MojoValue> dtypeMojoValues;
  for (DType dtype : dtypes)
    dtypeMojoValues.push_back(state.mlirDTypeToMojoType(dtype));
  return kStructStaticTuple[{kStructDType,
                             static_cast<uint64_t>(dtypeMojoValues.size())}](
      dtypeMojoValues);
}

// A loop's per-index closure, and the dtypes its body touches, from which the
// loop picks its SIMD width.
struct ForeachClosure {
  MojoValue lambda;
  MojoValue dtypes;
};

// Emits the per-index closure that runs `body`, a loop's body over
// `capturing`. The loop primitive's `Lambda` parameter needs a blanket `{var}`
// capture clause, the only convention that works for a closure capturing
// register-passable values (see `MojoBuilder::lambda`'s `captureConvention`).
// As in the fusion functors, each source is captured as its tile, so
// loads/stores go through `simd_{load_from,store_into}_tile`.
//
// The closure's comptime parameters are `[width, element_alignment]`;
// `TensorLoadOp`/`TensorStoreOp` read them from the context pushed below.
static FailureOr<ForeachClosure> emitForeachClosure(EmitMojoState &state,
                                                    Operation *op,
                                                    ValueRange capturing,
                                                    Region &body) {
  // Project each capture to the tile the closure captures plus its static
  // alignment, exactly as `emitMapFusionFunctor` does. Built here, in the
  // enclosing scope, so the `{var}` closure captures the tile locals (not the
  // slice) and can name the comptime spec alias.
  FailureOr<SmallVector<FusedCaptureInfo>> captureInfosOr =
      collectFusedCaptureInfos(state, op, capturing);
  if (failed(captureInfosOr))
    return failure();
  SmallVector<FusedCaptureInfo> captureInfos = *captureInfosOr;

  // The SIMD width comes from every dtype touched anywhere in the body.
  FailureOr<MojoValue> dtypesTuple = collectDtypesTuple(state, body);
  if (failed(dtypesTuple))
    return op->emitOpError("could not determine capture dtype");

  bool errOccurred = false;
  // Blanket `{var}` capture -- see the capture-convention note above.
  MojoValue lambdaVal = state.file->lambda(
      "lambda_",
      {NamedMojoDef::asVerbatim(kParameterWidth, kStructInt),
       NamedMojoDef::asVerbatim(kParameterElementAlignment, kStructInt, 1)},
      {NamedMojoDef::asVerbatim("idx", kStructCoord)},
      /*returnType=*/std::nullopt, MojoBuilder::LambdaInline::kAutomatic,
      /*raises=*/false, /*captureConvention=*/"var",
      [&](const FunctionBody &functionBody) {
        auto parametersScope = state.enterRegion<ElementwiseLambdaRegion>(
            /*width=*/functionBody.parameter(kParameterWidth),
            /*alignment=*/functionBody.parameter(kParameterElementAlignment));

        Block &block = body.front();
        ArrayRef<BlockArgument> args = block.getArguments();
        for (unsigned i = 0; i < captureInfos.size(); ++i) {
          // Record the captured tile for the body's loads/stores; the
          // closure captures trivial values only, so all are nameable here.
          const FusedCaptureInfo &info = captureInfos[i];
          state.setFusedTensorArgFor(
              args[i], {info.tile, info.spec.get(kParameterAlignment)});
        }
        state.setMojoValueFor(args.back(),
                              functionBody.arguments[0].resolvedName);

        errOccurred = llvm::any_of(block, [&](Operation &bodyOp) {
          return state.lowerOpToMojo(&bodyOp).failed();
        });
      });
  if (errOccurred)
    return failure();
  return ForeachClosure{lambdaVal, *dtypesTuple};
}

// The loop primitive picks a width that divides the limit: at compile time
// when it is an `Idx`, at launch when it is known only at run time. Widths are
// powers of two, so a run-time limit only needs the largest power of two
// dividing its dims, not their GCD.
LogicalResult CallForeachOp::emitMojo(EmitMojoState &state) {
  MojoValue context = state.getMojoValueFor(getDeviceContext());
  FailureOr<ForeachClosure> closure =
      emitForeachClosure(state, *this, getCapturing(), getBody());
  if (failed(closure))
    return failure();
  MojoValue simdWidth =
      kFnGetSimdWidthForDtypes[{closure->dtypes, context.get("target")}]({});
  SmallVector<MojoValue> arguments = {state.getMojoValueFor(getShape()),
                                      closure->lambda, context};
  appendMaxSimdWidthArg(arguments, getMaxSimdWidth(), getDynamicMaxSimdWidth(),
                        state);
  state.file->call(getCallee(), {kParameterPreferredSimdWidth.equal(simdWidth)},
                   arguments);
  return success();
}

// The registered primitive picks the SIMD width from the dtypes on the target
// the kernel compiles for:
//
//   def lambda_N[width: Int, element_alignment: Int = 1](idx: Coord) {var}:
//       ...  # the body
//   _graph_blob_foreach[dtypes = StaticTuple[DType, N](...)](shape, lambda_N)
LogicalResult GraphBlobForeachOp::emitMojo(EmitMojoState &state) {
  PrimitiveDeclOp primitive =
      state.registry.lookupPrimitive(getOperationName());
  if (!primitive)
    return emitOpError("no primitive is registered for this op");
  FailureOr<ForeachClosure> closure =
      emitForeachClosure(state, *this, getCapturing(), getBody());
  if (failed(closure))
    return failure();
  SmallVector<MojoValue> arguments = {state.getMojoValueFor(getShape()),
                                      closure->lambda};
  appendMaxSimdWidthArg(arguments, getMaxSimdWidth(), getDynamicMaxSimdWidth(),
                        state);
  state.file->call(MojoValue(primitiveMojoName(primitive)),
                   {kParameterDtypes.equal(closure->dtypes)}, arguments);
  return success();
}

LogicalResult AsyncUnpackOp::emitMojo(EmitMojoState &state) {
  MojoValue unpackedValue;
  mlir::TypedValue<mlir::Type> input = getInput();
  // The input is a `!mogg.async<T>`; switch on the wrapped element type `T`.
  mlir::Type inputType = cast<AsyncType>(input.getType()).getElementType();

  if (auto tensorSpec = dyn_cast<MGP::TensorSpecType>(inputType)) {

    MojoValue asyncUnpackFunc{kFnUnpackTensorSpec};
    unpackedValue = asyncUnpackFunc[int(tensorSpec.getRank())](
        {state.getMojoValueFor(input)});

  } else if (auto tensorType = dyn_cast<MGP::DeviceTensorType>(inputType)) {

    MojoValue asyncUnpackFunc{kFnUnpackTensor};
    MGP::TensorSpecType tensorSpec = tensorType.getTensorSpec();
    auto tensorRank = tensorSpec.getRank();
    auto bufferRank = tensorRank == 0 ? 1 : tensorRank;
    std::optional<DType> maybeDType = tensorSpec.getOptDType();
    if (!maybeDType)
      return emitError() << "Expected Tensor operand to have DType";

    SmallVector<MojoValue> params = {bufferRank, tensorRank,
                                     state.mlirDTypeToMojoType(*maybeDType)};
    // `kind` names how the tensor participates as a device graph input; the
    // Mojo default (`data`) is left implicit.
    if (tensorType.getMut())
      params.push_back(kParameterKind.equal(
          kStructDeviceGraphInputKind.get(kInputKindMutable)));
    else if (M::isHostPlaced(tensorType.getDevice()))
      params.push_back(kParameterKind.equal(
          kStructDeviceGraphInputKind.get(kInputKindHost)));
    unpackedValue = asyncUnpackFunc[params](state.getMojoValueFor(input));

  } else if (isa<MGP::DeviceBufferType>(inputType)) {

    // TODO: (GEX-2732) Move away from NDBuffer in primitives.mojo
    MojoValue asyncUnpackFunc{kFnUnpackBufferRef};
    unpackedValue = asyncUnpackFunc({state.getMojoValueFor(input)});

  } else if (auto context = dyn_cast<MGP::DeviceContextType>(inputType)) {

    // The graph's device is static, so type the context by it instead of
    // leaving every consumer to cast.
    llvm::StringRef mojoTarget = state.getMojoTargetFor(context.getDevice());
    MojoValue asyncUnpackFunc{kFnUnpackDeviceCtx};
    MojoValue deviceKind = MojoValue(context.getDevice().getLabel()).quote();
    if (!mojoTarget.empty()) {
      // The device's driver plugin names its target, so the context type
      // never depends on `default_accelerator()`.
      unpackedValue = asyncUnpackFunc[{deviceKind, MojoValue(mojoTarget)()}](
          {state.getMojoValueFor(input)});
    } else {
      unpackedValue =
          asyncUnpackFunc[{deviceKind}]({state.getMojoValueFor((input))});
    }

  } else if (isa<MGP::ContextType>(inputType)) {

    MojoValue asyncUnpackFunc{kFnUnpackStateCtx};
    unpackedValue = asyncUnpackFunc({state.getMojoValueFor((input))});

  } else {

    auto unpackPrimDecl =
        state.registry.lookupPrimitive(this->getOperationName());
    ASSERT_STREAM(unpackPrimDecl,
                  "Primitive not found for " << getOperationName().str());
    MojoValue moggAsyncUnpackFunc(primitiveMojoName(unpackPrimDecl));
    unpackedValue = moggAsyncUnpackFunc[{state.mlirTypeToMojoType(getType())}](
        state.getMojoValueFor(input));
  }

  state.setMojoValueFor(getResult(), state.file->var(unpackedValue));
  return success();
}

//===----------------------------------------------------------------------===//
// RebindOp
//===----------------------------------------------------------------------===//

LogicalResult RebindOp::emitMojo(EmitMojoState &state) {
  // Bridges an unpacked async handle (`mogg.async.unpack` result) to the
  // codegen handle a MOGG-ABI stub argument expects.
  Type resultType = getOutput().getType();

  // Context / dim casts are code-generation no-ops: `mogg.async.unpack`
  // already produced the Mojo type the stub expects (a `DeviceContext` or an
  // `Int`), so forward it unchanged.
  if (isa<MOGG::ContextType, MOGG::DimType>(resultType)) {
    state.setMojoValueFor(getResult(), state.getMojoValueFor(getInput()));
    return success();
  }

  // The input is the `OwnedByteBuffer` an `!mgp.buffer` unpacks to, and the
  // MOGG-ABI stub takes its byte view.
  if (isa<MOGG::PointerType>(resultType)) {
    state.setMojoValueFor(
        getResult(),
        state.file->var(
            OwnedByteBufferRef(state.getMojoValueFor(getInput())).view()));
    return success();
  }

  return emitOpError("mogg.rebind: unsupported result type for Mojo emission: ")
         << resultType;
}

//===----------------------------------------------------------------------===//
// AsyncPackOp
//===----------------------------------------------------------------------===//

LogicalResult AsyncPackOp::emitMojo(EmitMojoState &state) {
  // A `!mgp.tensor` value is a parametric `OwnedTensor[dtype, rank]`; its
  // generic overload would lose resolution to the `Some[Movable & Deinitable]`
  // overload (mis-packing it as an opaque Mojo value). Use the dedicated
  // tensor pack function, passing the true spec rank so a scalar (rank 0) is
  // not packed as the promoted rank-1 buffer view.
  MojoValue packed;
  if (auto tensorType = dyn_cast<MGP::DeviceTensorType>(getInput().getType())) {
    MGP::TensorSpecType tensorSpec = tensorType.getTensorSpec();
    MojoValue specRankParam(static_cast<uint64_t>(tensorSpec.getRank()));
    packed = state.file->var(kFnMoggAsyncPackOwnedTensorValue[{specRankParam}](
        {state.getMojoValueFor(getInput())}));
  } else {
    MojoValue input = state.getMojoValueFor(getInput());
    Type inputType = getInput().getType();

    // Trivial types are passed by value: transferring them produces compiler
    // warnings, or fails to compile when the emitter produced a literal
    // rather than a var.
    //
    // These types hold Mojo values that may be move-only, so the pack must
    // consume them.
    bool isMoveOnly =
        isa<MGP::WeightsRegistryType, MGP::StringType, MGP::DeviceGraphType>(
            inputType);
    if (!isa<mlir::IndexType, mlir::IntegerType, KGEN::SIMDType>(inputType) &&
        (isMoveOnly || getInput().hasOneUse()))
      input = input.transfer();
    // For every other supported type, overload resolution on
    // `mogg_async_pack_value` selects the right value-returning packer.
    packed = state.file->var(kFnMoggAsyncPackValue({input}));
  }

  state.setMojoValueFor(getResult(), packed);
  return success();
}

//===----------------------------------------------------------------------===//
// TensorInitOp
//===----------------------------------------------------------------------===//

/// The byte view of an `!mgp.buffer` value.
static MojoValue bufferBytes(EmitMojoState &state, Value buffer) {
  return OwnedByteBufferRef(state.getMojoValueFor(buffer)).view();
}

/// Emits the call to the `mogg_tensor_init`-family primitive `primitiveName`,
/// binding `op`'s single result.
static void emitTensorInitPrimitiveCall(EmitMojoState &state, Operation *op,
                                        StringRef primitiveName,
                                        Type resultType, ValueRange dims,
                                        MojoValue storage) {
  auto tensorTy = MO::dynCastFromTensorLike(resultType);
  MojoValue dTypeParam = state.mlirDTypeToMojoType(tensorTy.getDtype());
  // Encode the shape as a `Coord` (static dims as `Idx[N]`, dynamic dims as
  // `Scalar[DType.int](<dim>)`) and build a row-major `Layout`, whose Coord
  // element types convey the static/dynamic structure to `mogg_tensor_init`.
  auto shapeVar = state.file->var(
      state.getShapeAsCoordMojoValue(tensorTy.getShape(), dims));
  auto layoutVar = state.file->var(rowMajorLayout(shapeVar));
  auto primDecl = state.registry.lookupPrimitive(primitiveName);
  ASSERT_STREAM(primDecl, "Primitive not found for " << primitiveName.str());
  MojoValue primitive(primitiveMojoName(primDecl));
  state.setMojoValueFor(op->getResult(0),
                        state.file->var(primitive[{dTypeParam}](
                            {std::move(storage), layoutVar})));
}

LogicalResult TensorInitOp::emitMojo(EmitMojoState &state) {
  emitTensorInitPrimitiveCall(state, *this, getOperationName(), getType(),
                              getDims(), bufferBytes(state, getBuffer()));
  return success();
}

//===----------------------------------------------------------------------===//
// TensorArgInitOp
//===----------------------------------------------------------------------===//

static constexpr MojoStaticValue kDenseTensorArgAlias = "_MoggDenseTensorArg";

static constexpr MojoStaticValue kStableTensorArgAlias = "_MoggStableTensorArg";

// `_MoggShapeTensorArg`: shape functions run host-only, so this struct
// skips `_MoggTensorArg`'s device-passable machinery. `_data_visible`
// gates off `TileTensorable` for a bare `Tensor` bound.
// Emitted once per module, guarded by
// `EmitMojoState::declare`.
static constexpr MojoStaticValue kShapeTensorArgStructName =
    "_MoggShapeTensorArg";

/// Emit `_MoggShapeTensorArg[dtype, layoutType, alignment, dataVisible](ptr,
/// layout)`, the host-only shape-lane counterpart, defined once per module.
static MojoValue emitShapeTensorArg(EmitMojoState &state, MojoValue dtype,
                                    MojoValue layoutType, MojoValue alignment,
                                    MojoValue dataVisible, MojoValue ptr,
                                    MojoValue layout) {
  state.declare(kShapeTensorArgumentDefinitions);
  return state.file->var(
      kShapeTensorArgStructName[{dtype, layoutType, alignment, dataVisible}](
          {ptr, layout}));
}

/// Emit `<alias>[params...](ptr, layout)` for an execute-lane trait tensor
/// argument, defining the shared struct and its lane aliases once per module.
/// `alias` is `kDenseTensorArgAlias` (`[dtype, layoutType, alignment, io,
/// devicePassable]`) or `kStableTensorArgAlias`
/// (`[dtype, layoutType, alignment, io]`). The runtime args are a
/// `Pointer[NoneType, MutAnyOrigin]` and the layout; callers source them from
/// a stub-bound capture or a codegen slice (via `mogg.trait.create`). For a
/// stable argument `ptr` is the slot address.
static MojoValue emitTensorArg(EmitMojoState &state, MojoStaticValue alias,
                               ArrayRef<MojoValue> params, MojoValue ptr,
                               MojoValue layout) {
  state.declare(kTensorArgumentDefinitions);
  return state.file->var(alias[params]({ptr, layout}));
}

LogicalResult TensorArgInitOp::emitMojo(EmitMojoState &state) {
  auto tensorTy = MO::dynCastFromTensorLike(getType());
  if (!tensorTy)
    return emitOpError("expected a tensor-like result type");

  MojoValue dTypeParam = state.mlirDTypeToMojoType(tensorTy.getDtype());
  auto shapeVar = state.file->var(
      state.getShapeAsCoordMojoValue(tensorTy.getShape(), getDims()));
  auto layoutVar = state.file->var(rowMajorLayout(shapeVar));
  MojoValue layoutType = kFnTypeOf({layoutVar});

  // Shape-function args assemble the host-only `_MoggShapeTensorArg`;
  // unlike the execute lane, there's no device-passable flavor to probe
  // for. `_data_visible` reflects the contract's written bound.
  if (getContract().getRole() == MOGG::TensorArgRoleKind::none) {
    MOGG::TensorArgBoundKind bound = getContract().getBound();
    if (bound == MOGG::TensorArgBoundKind::unspecified)
      return emitOpError("shape-function tensor argument has an unspecified "
                         "bound; expected tensor, dense, or tile");
    bool dataVisible = bound != MOGG::TensorArgBoundKind::tensor;
    MojoValue alignmentParam(
        static_cast<uint64_t>(M::Driver::getPreferredAlignment(
            MO::getDeviceOrDefaultAny(tensorTy).getLabel().str())));
    MojoValue ptr =
        OpaquePointerRef(
            OwnedByteBufferRef(state.getMojoValueFor(getBuffer())).unsafePtr())
            .bitcast(kComptimeDTypeNoneType)();
    state.setMojoValueFor(getResult(),
                          emitShapeTensorArg(state, dTypeParam, layoutType,
                                             alignmentParam, dataVisible, ptr,
                                             layoutVar));
    return success();
  }

  // Region→stub boundary: emit minimal buffer capture (pointer + layout).
  state.declare(kTensorBufferCaptureDefinitions);
  MojoValue rawUnsafePtr =
      OwnedByteBufferRef(state.getMojoValueFor(getBuffer())).unsafePtr();
  MojoValue ptr = state.file->var(
      llvm::formatv("{0}.unsafe_bitcast[Scalar[{1}]]().unsafe_mut_cast[True]()"
                    ".unsafe_origin_cast[MutUnsafeUntrackedOrigin]()",
                    rawUnsafePtr.text, dTypeParam.text)
          .str());
  MojoValue structName("_MoggTensorBufferCapture");
  state.setMojoValueFor(
      getResult(),
      state.file->var(structName[{dTypeParam, layoutType}]({ptr, layoutVar})));

  return success();
}

LogicalResult TraitCreateOp::emitMojo(EmitMojoState &state) {
  // Re-present the codegen tensor (a `TileTensor` from `mogg.tensor.create`,
  // or a view) as the trait argument, sourcing pointer and layout off the
  // tensor so any producer works, including a non-row-major view. A tensor
  // over a stable `!mgp.tensor` holds the slot address as its pointer, which
  // is what a `Stable` argument wraps.
  TileTensorRef tensor(state.getMojoValueFor(getTensor()));
  MOGG::TensorArgContractAttr contract = getContract();

  MojoValue dTypeParam(
      llvm::formatv("type_of({0}).dtype", tensor.value.text).str());
  MojoValue layoutArg = state.file->var(tensor.layout());
  MojoValue layoutType = kFnTypeOf({layoutArg});
  MojoValue ptrArg = state.file->var(
      llvm::formatv("{0}.unsafe_bitcast[NoneType]().as_unsafe_any_origin()",
                    tensor.unsafePtr().text)
          .str());

  // Device is on the op (like `mogg.tensor.create`), so alignment and the
  // device-passable / tile-projection flavors are picked locally.
  StringRef deviceLabel = getDevice();
  MojoValue alignmentParam(static_cast<uint64_t>(
      M::Driver::getPreferredAlignment(deviceLabel.str())));

  // A role-less contract is the host-only shape lane; the written bound decides
  // whether element data is visible.
  if (contract.getRole() == MOGG::TensorArgRoleKind::none) {
    MOGG::TensorArgBoundKind bound = contract.getBound();
    if (bound == MOGG::TensorArgBoundKind::unspecified)
      return emitOpError("shape-function trait argument has an unspecified "
                         "bound; expected tensor, dense, or tile");
    bool dataVisible = bound != MOGG::TensorArgBoundKind::tensor;
    state.setMojoValueFor(getResult(),
                          emitShapeTensorArg(state, dTypeParam, layoutType,
                                             alignmentParam, dataVisible,
                                             ptrArg, layoutArg));
    return success();
  }

  MojoValue ioParam = [&] {
    MojoValue ioStruct("_MoggTensorIO");
    switch (contract.getRole()) {
    case MOGG::TensorArgRoleKind::input:
      return ioStruct.get("INPUT");
    case MOGG::TensorArgRoleKind::output:
      return ioStruct.get("OUTPUT");
    case MOGG::TensorArgRoleKind::mutable_input:
      return ioStruct.get("MUTABLE_INPUT");
    case MOGG::TensorArgRoleKind::none:
      llvm_unreachable("shape lane handled above");
    }
    llvm_unreachable("unhandled TensorArgRoleKind");
  }();
  if (contract.getStable()) {
    if (deviceLabel == kCPULabel)
      return emitOpError("Stable trait argument requires a device kernel; a "
                         "stable address slot cannot be read on the host");
    state.setMojoValueFor(
        getResult(),
        emitTensorArg(state, kStableTensorArgAlias,
                      {dTypeParam, layoutType, alignmentParam, ioParam}, ptrArg,
                      layoutArg));
    return success();
  }

  bool devicePassable = deviceLabel != kCPULabel;
  state.setMojoValueFor(getResult(),
                        emitTensorArg(state, kDenseTensorArgAlias,
                                      {dTypeParam, layoutType, alignmentParam,
                                       ioParam, devicePassable},
                                      ptrArg, layoutArg));
  return success();
}

// Projects a stub-call operand to the bare view the kernel consumes: a
// `!mgp.buffer` / `!mgp.tensor` value is a storage-carrying composite
// (`OwnedByteBuffer` / `OwnedTensor`), so unwrap its `.view` / `.tensor` before
// passing it to the kernel stub.
static SmallVector<MojoValue>
getStubCallOperands(EmitMojoState &state, Operation::operand_range ops) {
  SmallVector<MojoValue> operands;
  operands.reserve(llvm::range_size(ops));
  for (Value operand : ops) {
    MojoValue mojoVal = state.getMojoValueFor(operand);
    if (isa<MGP::DeviceBufferType>(operand.getType()))
      mojoVal = OwnedByteBufferRef(mojoVal).view();
    else if (isa<MGP::DeviceTensorType>(operand.getType()))
      mojoVal = OwnedTensorRef(mojoVal).tensor();
    operands.push_back(mojoVal);
  }
  return operands;
}

LogicalResult CallOp::emitMojo(EmitMojoState &state) {
  SmallVector<MojoValue> operands = state.getMojoValuesFor(getInputs());
  state.file->newline();
  MojoValue func(getName());
  if (getNumResults() > 1) {
    // A stub with several results returns them as one tuple; bind one value
    // per result so each consumer sees a single SSA value.
    MojoValue tuple = state.file->var(func(operands));
    for (auto [idx, result] : llvm::enumerate(getResults()))
      state.setMojoValueFor(result,
                            state.file->var(tuple[MojoValue(uint64_t(idx))]));
  } else if (getNumResults() == 1) {
    state.setMojoValueFor(getResult(0), state.file->var(func(operands)));
  } else {
    state.file->call(func, {}, operands);
  }
  state.file->newline();

  return success();
}

LogicalResult CallAsyncOp::emitMojo(EmitMojoState &state) {
  state.file->newline();

  // 1. Create error slot: var error_N = Optional[Error]()
  MojoValue errorVar = state.file->var(kComptimeOptionalErrorEmpty,
                                       /*cache=*/false);

  // 2. Create the body that calls the stub.
  SmallVector<MojoValue> stubArgs = getStubCallOperands(state, getOperands());
  MojoValue stubFunc(getName().str());

  std::string captures = llvm::formatv("mut {0}, imm", errorVar.text).str();
  MojoValue wrapper = state.file->lambda(
      "wrapper", /*parameters=*/{}, /*arguments=*/{},
      /*returnType=*/kComptimeNone, MojoBuilder::LambdaInline::kAlways,
      /*raises=*/false, captures, [&](const FunctionBody &) {
        state.file
            ->try_([&]() {
              state.file->call(stubFunc, /*parameters=*/{}, stubArgs);
            })
            .except([&](const MojoValue &errVar) {
              state.file->assign(errorVar, MojoValue(errVar.text + "^"));
            });
      });

  // 3. Start the body. GPU launches pin it to the device's NUMA-affine CPU
  // worker; otherwise any worker takes it. The device ID is
  // `$affinity_device_id` (I64Attr) because codegen device refs are
  // label-only.
  //   var task_N = std.runtime._asyncrt.Fork(wrapper_N)
  //   task_N.start([desired_worker_id=worker_id_N])
  MojoValue taskVar = state.file->var(kStructFork({wrapper}), /*cache=*/false);
  SmallVector<MojoValue, 1> startArgs;
  if (auto affinityId = getAffinityDeviceIdAttr()) {
    int64_t deviceId = affinityId.getInt();
    // var worker_id_N = max.runtime.asyncrt.task_id_for_device(<deviceId>)
    MojoValue workerIdVar = state.file->var(kFnTaskIdForDevice({deviceId}),
                                            /*cache=*/false);
    startArgs.push_back(MojoForkRef::desiredWorkerIdArg(workerIdVar));
  }
  state.file->call(MojoForkRef(taskVar).start(), /*parameters=*/{}, startArgs);

  // 4. Record task handle info for AsyncJoinOp to consume
  state.taskHandleInfos[getTaskHandle()] = {taskVar, errorVar};

  state.file->newline();
  return success();
}

//===----------------------------------------------------------------------===//
// AsyncReadyOp
//===----------------------------------------------------------------------===//

LogicalResult AsyncReadyOp::emitMojo(EmitMojoState &state) {
  // Produce a fresh chain AnyAsyncValueRef.
  MojoValue ready = state.file->var(kFnMoggAsyncReadyValue(/*operands=*/{}));
  state.setMojoValueFor(getResult(), ready);
  return success();
}

LogicalResult AsyncJoinOp::emitMojo(EmitMojoState &state) {
  // Wait for all tasks to complete before checking any errors.
  for (Value taskHandle : getTaskHandles()) {
    auto it = state.taskHandleInfos.find(taskHandle);
    if (it == state.taskHandleInfos.end())
      return emitOpError("missing TaskHandleInfo for operand");
    state.file->keepAlive(MojoForkRef(it->second.task).wait());
  }

  auto checkTaskErrPrimDecl =
      state.registry.lookupPrimitive(getOperationName());
  MojoValue checkErrorFunc(primitiveMojoName(checkTaskErrPrimDecl));

  for (Value taskHandle : getTaskHandles()) {
    auto &info = state.taskHandleInfos[taskHandle];
    state.file->call(checkErrorFunc, {}, {info.error});
  }

  return success();
}

//===----------------------------------------------------------------------===//
// ChainDummyOp
//===----------------------------------------------------------------------===//

LogicalResult ChainDummyOp::emitMojo(EmitMojoState &) {
  // Do nothing because the consuming op should never be using the chain.
  return success();
}

//===----------------------------------------------------------------------===//
// ChainSinkOp
//===----------------------------------------------------------------------===//

LogicalResult ChainSinkOp::emitMojo(EmitMojoState &) {
  // The producing op never returns a chain.
  return success();
}

LogicalResult CallElementwiseOp::emitMojo(EmitMojoState &state) {
  SmallVector<MojoValue> inputs = state.getMojoValuesFor(getInputs());

  KernelDeclAdaptor ewAdaptor(
      state.registry.lookupKernelBySymName(getCallee()));
  FailureOr<MojoValue> call = emitElementwiseCallExpr(
      state, *this,
      ewAdaptor.isElementwise() ? KernelFunctionKind::Elementwise
                                : KernelFunctionKind::Execute,
      inputs);
  if (failed(call))
    return failure();
  state.setMojoValueFor(getOutputs().front(), state.file->var(*call));
  return success();
}

//===----------------------------------------------------------------------===//
// EmptyBufferOp
//===----------------------------------------------------------------------===//

LogicalResult EmptyBufferOp::emitMojo(EmitMojoState &state) {
  state.setMojoValueFor(getResult(), state.file->var(kFnMgpEmptyBuffer({})));
  return success();
}

LogicalResult CallShapeOp::emitMojo(EmitMojoState &state) {
  SmallVector<MojoValue> kernelOperands;
  for (Value operand : getOperands())
    kernelOperands.push_back(state.getMojoValueFor(operand));

  // Infer any kernel parameters required by the shape function.
  auto inferParam = [&](StringRef paramName) -> ErrorOr<MojoValue> {
    return state.inferDefaultKernelParamValue(*this, paramName,
                                              getKernelParamAttr());
  };
  ShapeFunctionDeclOp shapeDecl =
      state.registry.lookupShapeFunctionBySymName(getCallee());
  auto maybeParams = inferKernelParameters(shapeDecl, inferParam);
  if (maybeParams.isError())
    return emitError() << "Failed to infer all the kernel parameters: "
                       << maybeParams.takeError();

  // `shape_func_result` erases the static dims of the shape function's
  // `Coord` to give the `!mogg.shape_func_result` form.
  MojoValue shapeFn(getCallee());
  MojoValue shape =
      shapeFn[maybeParams->structParameters][maybeParams->functionParameters](
          kernelOperands);
  state.setMojoValueFor(getResult(),
                        state.file->var(kFnShapeFuncResult({shape})));
  state.genAllKeepAliveStatements();
  return success();
}

//   var size = Coord(Scalar[DType.int](
//       Kernel[...].workspace_size[...](tensor0, ...)))
LogicalResult CallWorkspaceSizeOp::emitMojo(EmitMojoState &state) {
  KernelDeclAdaptor adaptor(state.registry.lookupKernelBySymName(getCallee()));
  ArrayRef<KernelDeclOperandAdaptor> arguments =
      adaptor.workspaceSizeFunction->inputArguments;

  // `workspace_size` binds each tensor by `Tensor` alone, so it gets the shape
  // and no data.
  MojoValue noData =
      kStructPointer[{scalarOfDType(kStructDType.get(kEnumDTypeInt8)),
                      kComptimeMutAnyOrigin}]
          .get(OpaquePointerRef::kUnsafeDangling)()
          .get(OpaquePointerRef::kBitcast)[kComptimeDTypeNoneType]();
  SmallVector<MojoValue> tensors;
  for (auto [shape, type] : llvm::zip_equal(
           getShapes(), getInputTypes().getAsValueRange<TypeAttr>())) {
    MojoValue layout =
        state.file->var(rowMajorLayout(state.getMojoValueFor(shape)));
    tensors.push_back(emitShapeTensorArg(
        state, state.mlirDTypeToMojoType(cast<MO::TensorType>(type).getDtype()),
        kFnTypeOf({layout}), /*alignment=*/MojoValue(uint64_t(1)),
        /*dataVisible=*/false, noData, layout));
  }

  // `mogg-verify-kernels` allows one `TensorTuple` among the inputs, so it
  // takes the tensors the single arguments leave.
  size_t numSingle =
      llvm::count_if(arguments, [](const KernelDeclOperandAdaptor &arg) {
        return !arg.isVariadicTensorType();
      });
  bool hasTuple = numSingle != arguments.size();
  if (hasTuple ? tensors.size() < numSingle : tensors.size() != numSingle)
    return emitOpError("got ")
           << tensors.size() << " tensor(s) for the " << arguments.size()
           << " argument(s) of '"
           << adaptor.workspaceSizeFunction->fullyResolvedName.strref() << "'";
  size_t tupleSize = tensors.size() - numSingle;

  SmallVector<MojoValue> operands;
  ArrayRef<MojoValue> remaining = tensors;
  for (const KernelDeclOperandAdaptor &arg : arguments) {
    size_t count = arg.isVariadicTensorType() ? tupleSize : 1;
    ArrayRef<MojoValue> taken = remaining.take_front(count);
    remaining = remaining.drop_front(count);
    if (!arg.isVariadicTensorType()) {
      operands.push_back(taken.front());
      continue;
    }
    SmallVector<MojoValue> elementTypes;
    for (const MojoValue &tensor : taken)
      elementTypes.push_back(kFnTypeOf({tensor}));
    operands.push_back(
        state.file->var(kStructTensorTuple[elementTypes](taken)));
  }

  FailureOr<KernelCallee> workspaceSize = resolveKernelCallee(
      *this, state, adaptor, KernelFunctionKind::WorkspaceSize,
      getKernelParamAttr());
  if (failed(workspaceSize))
    return failure();
  // The size is a shape of rank 1, which `mogg.shape_result.__getitem__`
  // indexes.
  MojoValue scalarInt = scalarOfDType(kStructDType.get(kEnumDTypeInt));
  MojoValue shape = kStructCoord({scalarInt({(*workspaceSize)(operands)})});
  state.setMojoValueFor(getResult(),
                        state.file->var(kFnShapeFuncResult({shape})));
  state.genAllKeepAliveStatements();
  return success();
}

LogicalResult ShapeResultGetItemOp::emitMojo(EmitMojoState &state) {
  const MojoValue &shapeValue = state.getMojoValueFor(getShape());
  int64_t index = getIndex().getValue().getSExtValue();

  MojoValue indexValue = std::to_string(index);
  state.setMojoValueFor(getResult(), kStructInt({shapeValue[{indexValue}]}));

  return success();
}

//===----------------------------------------------------------------------===//
// ConstantScalarOp
//===----------------------------------------------------------------------===//

/// Convert a scalar-constant attribute (IntegerAttr or FloatAttr) to a Mojo
/// literal an elementwise call can splat (e.g.
/// `Add.elementwise[dtype = ...](lhs_simd, 2.0)`), or std::nullopt.
static std::optional<MojoValue>
scalarConstantAttrToMojoLiteral(TypedAttr attr) {
  if (auto intScalar = MO::tryGetConstantInt(attr))
    return MojoValue(*intScalar);
  // `tryGetConstantFloat` returning a value guarantees `attr` is a FloatAttr.
  auto floatScalar = MO::tryGetConstantFloat(attr);
  if (!floatScalar)
    return std::nullopt;
  auto floatAttr = cast<mlir::FloatAttr>(attr);

  // inf/nan have no Mojo float-literal spelling, so construct them via the
  // numerics helpers parameterized on the scalar's dtype.
  if (std::isinf(*floatScalar) || std::isnan(*floatScalar)) {
    ErrorOr<DType> dtypeOr = M::MO::fromMLIRType(floatAttr.getType());
    if (dtypeOr.isError())
      return std::nullopt;
    MojoValue dtype = EmitMojoState::mlirDTypeToMojoType(*dtypeOr);
    if (std::isnan(*floatScalar))
      return kFnNumericsNan[{dtype}]();
    MojoValue inf = kFnNumericsInf[{dtype}]();
    if (std::signbit(*floatScalar))
      return MojoValue("-" + inf.text);
    return inf;
  }

  // Render the finite value as a Mojo float literal (formatting lives in the
  // MojoValue APFloat constructor).
  return floatAttr.getValue();
}

LogicalResult ConstantScalarOp::emitMojo(EmitMojoState &state) {
  std::optional<MojoValue> literal =
      scalarConstantAttrToMojoLiteral(getValue());
  if (!literal)
    return emitError("TODO: unsupported scalar type");

  // Splat a SIMD constant to the closure's width: Mojo infers an elementwise
  // call's width from its SIMD operands, so an unsplatted first-operand
  // constant would fail inference. A tile call's literal stays bare.
  if (auto simd = dyn_cast<SimdType>(getResult().getType())) {
    ErrorOr<DType> dtypeOr = M::MO::fromMLIRType(simd.getElementType());
    ASSERT_STREAM(!dtypeOr.isError(), "verified element type " << simd);
    MojoValue simdTy = EmitMojoState::getSIMDType(
        *dtypeOr, state.currentRegion<ElementwiseLambdaRegion>().width());
    literal = simdTy({*literal});
  }

  state.setMojoValueFor(getResult(), *literal);
  return success();
}

//===----------------------------------------------------------------------===//
// OutputOp
//===----------------------------------------------------------------------===//

LogicalResult OutputOp::emitMojo(EmitMojoState &state) {
  // Only the MGP ABI hands results back through the `void**` slot vector, so
  // only it populates `state.mojoReturnValues`.
  auto kernelStub = getOperation()->getParentOfType<MOGG::FuncOp>();
  if (!kernelStub || kernelStub.getAbi() != MOGG::ABIKind::MGP)
    return success();

  // `mogg.output` operands are the async-returned outputs, in slot order. Each
  // producer (mogg.async.pack/ready/error) has emitted an AnyAsyncValueRef
  // value; assign them into the corresponding output slots here.
  for (auto [idx, operand] : llvm::enumerate(getOperands())) {
    MojoValue value = state.getMojoValueFor(operand);
    state.file->call(kFnMoggAssignAsyncValue, {},
                     {state.mojoReturnValues[idx], value});
  }
  return success();
}

//===----------------------------------------------------------------------===//
// YieldOp
//===----------------------------------------------------------------------===//

LogicalResult YieldOp::emitMojo(EmitMojoState &state) {
  // Routes a region's produced value to one of the parent's results:
  // `mogg.try` forwarding a branch's, or `mogg.with_trace` forwarding a traced
  // dispatch's. Its other parents carry nothing out this way.
  Operation *parent = getOperation()->getParentOp();
  if (!isa<MOGG::TryOp, MOGG::WithTraceOp>(parent))
    return success();

  for (auto [operand, result] :
       llvm::zip_equal(getOperands(), parent->getResults()))
    state.file->assign(state.getMojoValueFor(result),
                       state.getMojoValueFor(operand));

  return success();
}

LogicalResult WithTraceOp::emitMojo(EmitMojoState &state) {
  // Find the enclosing FuncOp to get the device and fusion info.
  auto kernelStubOp = getOperation()->getParentOfType<MOGG::FuncOp>();
  if (!kernelStubOp)
    return emitOpError("WithTraceOp must be nested in a FuncOp");

  std::string deviceLabel = kernelStubOp.getDevice().str();
  // Distinct chains mean a kernel body shared by two non-nested
  // profile_scope()s (MergeIdenticalFuncs merges their locations);
  // formatProfileScope marks that with `:` rather than `/`. The scope follows
  // the kernel name (unlike AddTryExceptBlocks' `[scope] __<stub>`) so the
  // fusion-info name leads the trace.
  std::string traceName =
      kernelStubOp.getFusionInfoAttr().toString(/*includeLineNumbers=*/false,
                                                /*quote=*/false,
                                                /*stripDialectPrefixes=*/true) +
      formatProfileScope(collectProfileScopeLayers(kernelStubOp.getLoc()),
                         false);

  // Build compact source traceback from FusedLoc metadata set by
  // AttachPythonStackTraces, to surface Python call sites in NVTX markers.
  std::string sourceDetail = collectCompactSourceNotes(kernelStubOp.getLoc());

  // Find the context argument (if present) to include task_id in Trace.
  MojoValue contextMojoArg;
  for (auto mlirArg : kernelStubOp.getBody().getArguments()) {
    if (isa<MOGG::ContextType>(mlirArg.getType())) {
      contextMojoArg = state.getMojoValueFor(mlirArg);
      break;
    }
  }

  // Build: Trace[TraceLevel.OP, target=StaticString("device")]("name"[,
  // detail=..., task_id=...])
  SmallVector<MojoValue> traceParams = {
      kEnumTraceLevelOp, kMoggTargetParameterName.equal(kStructStaticString(
                             {MojoValue(deviceLabel).quote()}))};
  SmallVector<MojoValue> traceOperands = {MojoValue(traceName).quote()};
  if (!sourceDetail.empty())
    traceOperands.push_back(MojoValue("\n" + sourceDetail).quote());
  if (!contextMojoArg.text.empty())
    traceOperands.push_back(
        kParameterTaskId.equal(kFnGetSafeTaskId({contextMojoArg})));
  MojoValue traceExpr = kStructTrace[traceParams](traceOperands);

  // Declare a variable per result before the `with`, so the yield inside can
  // assign it and the op consuming this trace's results still sees it in scope.
  // Same shape `TryOp::emitMojo` uses for a non-MGP ABI.
  for (OpResult result : getResults())
    state.setMojoValueFor(result, state.file->varDecl(state.mlirTypeToMojoType(
                                      result.getType())));

  bool errOccurred = false;
  state.file->with_(traceExpr, [&]() {
    for (auto &op : getBody().getOps()) {
      if (state.lowerOpToMojo(&op).failed()) {
        errOccurred = true;
        return;
      }
    }
  });

  if (!errOccurred)
    state.genAllKeepAliveStatements();

  return failure(errOccurred);
}

LogicalResult ProfileScopeBeginOp::emitMojo(EmitMojoState &state) {
  // Build the Trace object: Trace[TraceLevel.OP, target=StaticString(device)]
  // ("[scope] region_name") and call start() on it.
  auto kernelStubOp = getOperation()->getParentOfType<MOGG::FuncOp>();
  if (!kernelStubOp)
    return emitOpError("ProfileScopeBeginOp must be nested in a FuncOp");

  std::string deviceLabel = kernelStubOp.getDevice().str();

  SmallVector<MojoValue> traceParams = {
      kEnumTraceLevelOp, kMoggTargetParameterName.equal(kStructStaticString(
                             {MojoValue(deviceLabel).quote()}))};
  SmallVector<MojoValue> traceOperands = {MojoValue(getName()).quote()};
  if (auto color = getColor())
    traceOperands.push_back(
        kParameterColor.equal(kStructColor({MojoValue(*color).quote()})));
  MojoValue traceExpr = kStructTrace[traceParams](traceOperands);

  MojoValue traceVar = state.file->var(traceExpr, /*cache=*/false);
  state.setMojoValueFor(getRange(), traceVar);
  state.file->call(MojoValue(traceVar).get(kFnTraceStart), {}, {});
  return success();
}

LogicalResult ProfileScopeEndOp::emitMojo(EmitMojoState &state) {
  MojoValue traceVar = state.getMojoValueFor(getRange());
  state.file->call(MojoValue(traceVar).get(kFnTraceEnd), {}, {});
  return success();
}

LogicalResult RaiseOp::emitMojo(EmitMojoState &state) {
  // Find the enclosing FuncOp for kernel context (name, fusion info,
  // source tracebacks).
  auto kernelStubOp = getOperation()->getParentOfType<MOGG::FuncOp>();
  if (!kernelStubOp)
    return emitOpError("RaiseOp must be nested in a FuncOp");

  std::string stubName = kernelStubOp.getSymNameAttr().str();

  std::string fusionInfoContent =
      kernelStubOp.getFusionInfoAttr().toPrettyTree({}, /*indent=*/true);

  // Build source traceback content from FusedLoc metadata set by
  // AttachPythonStackTraces.
  auto notesList = collectSourceNotes(kernelStubOp.getLoc());
  std::string tracebackContent;
  if (!notesList.empty()) {
    llvm::raw_string_ostream os(tracebackContent);
    constexpr size_t kMaxInlineTraces = 32;
    size_t numShown = std::min(notesList.size(), kMaxInlineTraces);
    for (size_t i = 0; i < numShown; ++i)
      os << notesList[i] << '\n';
    if (notesList.size() > 1) {
      os << "\nNote: " << notesList.size()
         << " distinct Python source locations contributed ops to this fused"
            " kernel. ";
      if (numShown == notesList.size()) {
        os << "The source traceback for each location is above.\n";
      } else {
        os << "Only the first " << kMaxInlineTraces
           << " source tracebacks are shown above.\n";
      }
    }
  }

  auto fmtErrPrimDecl =
      state.registry.lookupPrimitive(this->getOperationName());
  ASSERT_STREAM(fmtErrPrimDecl,
                "Primitive not found for " << getOperationName().str());
  MojoValue formatKernelErrorFunc(primitiveMojoName(fmtErrPrimDecl));
  MojoValue errorExpr = state.getMojoValueFor(getError());
  SmallVector<MojoValue> args = {
      MojoValue(stubName).quote(),
      errorExpr,
      MojoValue(fusionInfoContent).escape(),
      MojoValue(tracebackContent).escape(),
  };
  auto formattedErr = state.file->var(formatKernelErrorFunc(args));
  state.file->raise(formattedErr.transfer());

  return success();
}

//===----------------------------------------------------------------------===//
// TryOp
//===----------------------------------------------------------------------===//

LogicalResult TryOp::emitMojo(EmitMojoState &state) {
  // Declare result variables for both branches' yields and the consuming
  // mogg.output. MGP forwards async values (its except block sets an error on
  // each), so those are `AnyAsyncValueRef`; other ABIs forward the result type
  // and raise instead, so only the try branch assigns.
  auto stubOp = getOperation()->getParentOfType<MOGG::FuncOp>();
  bool isMGPAbi = stubOp && stubOp.getAbi() == MOGG::ABIKind::MGP;
  for (OpResult result : getResults()) {
    MojoValue resultVar =
        isMGPAbi
            ? state.file->var(kStructAnyAsyncValueRef(),
                              /*cache=*/false)
            : state.file->varDecl(state.mlirTypeToMojoType(result.getType()));
    state.setMojoValueFor(result, resultVar);
  }

  // MOGG ABI stubs catch, format with kernel context, and re-raise; this only
  // emits the try/except structure. AsyncErrorOp::emitMojo adds the region
  // name.
  bool errOccurred = false;
  state.file
      ->try_([&]() {
        for (auto &op : getTryRegion().getOps()) {
          if (state.lowerOpToMojo(&op).failed()) {
            errOccurred = true;
            return;
          }
        }
      })
      .except([&](const MojoValue &e) {
        state.setMojoValueFor(getExceptRegion().getArgument(0), e);
        errOccurred |=
            llvm::any_of(getExceptRegion().getOps(), [&](mlir::Operation &op) {
              return state.lowerOpToMojo(&op).failed();
            });
      });

  return failure(errOccurred);
}

//===----------------------------------------------------------------------===//
// AsyncErrorOp
//===----------------------------------------------------------------------===//

LogicalResult AsyncErrorOp::emitMojo(EmitMojoState &state) {
  MojoValue errorExpr = state.getMojoValueFor(getError());

  // Get the parent MGP region name for the error header.
  std::string regionName;
  if (auto parentKernel = getOperation()->getParentOfType<MOGG::FuncOp>())
    regionName = parentKernel.getSymNameAttr().str();

  // Format the error with the region name prefix.
  auto fmtRegionErrPrimDecl =
      state.registry.lookupPrimitive(kMoggPrimitiveFormatRegionError);
  ASSERT_STREAM(fmtRegionErrPrimDecl,
                "format_region_error primitive not found");
  MojoValue formatRegionErrorFunc(primitiveMojoName(fmtRegionErrPrimDecl));
  MojoValue formattedErr = state.file->var(
      formatRegionErrorFunc({MojoValue(regionName).quote(), errorExpr}));

  // Produce a fresh error AnyAsyncValueRef. The actual output slot assignment
  // is emitted by the mogg.output terminator (which consumes the TryOp result).
  MojoValue errorValue =
      state.file->var(kFnMoggAsyncErrorValue({formattedErr}));
  state.setMojoValueFor(getResult(), errorValue);

  return success();
}

//===----------------------------------------------------------------------===//
// ShapeInitOp
//===----------------------------------------------------------------------===//

LogicalResult ShapeInitOp::emitMojo(EmitMojoState &state) {
  MojoValue shapeValue =
      state.getShapeAsCoordMojoValue(getShape(), getDynamicDims());
  state.setMojoValueFor(getResult(), shapeValue);
  return success();
}
