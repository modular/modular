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
// Interfaces for MAP ops.
//
//===----------------------------------------------------------------------===//

#ifndef GENERICML_GRAPHCOMPILER_MAPDIALECT_MAPOPINTERFACES_TD
#define GENERICML_GRAPHCOMPILER_MAPDIALECT_MAPOPINTERFACES_TD

include "mlir/IR/OpBase.td"

def MAP_CapturingFusionClosure : OpInterface<"CapturingFusionClosure"> {
  let description = [{
    Common interface for the three closure kinds a `map.iter.opaque` (or a
    to-be-outlined `map.iter.elementwise`) holds: `map.iter.elementwise.body`,
    `map.iter.prologue`, and `map.iter.epilogue`. Each is a single-block,
    isolated-from-above region reaching every outer value through a
    `$captures` operand, shadowed as the block's trailing arguments.
  }];

  let cppNamespace = "::M::MAP";

  let methods = [
    InterfaceMethod<
      "Returns the closure's single-block body region.",
      "::mlir::Region &", "getBody", (ins),
      "return $_op.getBody();"
    >,
    InterfaceMethod<
      "Returns the outer-scope values this closure captures.",
      "::mlir::ValueRange", "getCaptures", (ins),
      "return $_op.getCaptures();"
    >,
    InterfaceMethod<
      "Returns the body block arguments shadowing getCaptures(), one to "
      "one, in the same order -- always the trailing block arguments.",
      "::mlir::Block::BlockArgListType", "getCaptureBlockArgs", (ins),
      [{
        return $_op.getBody().front().getArguments().take_back(
            $_op.getCaptures().size());
      }]
    >,
    InterfaceMethod<
      "Returns the outer-scope value `arg` shadows, or null when `arg` is not "
      "one of this closure's capture block args (e.g. the index, or an "
      "epilogue's stored value). The inverse of getCaptureBlockArgs().",
      "::mlir::Value", "getCaptureFor", (ins "::mlir::BlockArgument":$arg),
      [{
        // Reached through the interface, not `$_op`: a default body is emitted
        // per concrete op, and `getCaptureBlockArgs` is itself an interface
        // default rather than a member of `IterElementwiseBodyOp` & co.
        auto closure =
            ::mlir::cast<::M::MAP::CapturingFusionClosure>($_op.getOperation());
        ::mlir::Block::BlockArgListType captureArgs =
            closure.getCaptureBlockArgs();
        for (unsigned i = 0, e = captureArgs.size(); i < e; ++i)
          if (captureArgs[i] == arg)
            return closure.getCaptures()[i];
        return {};
      }]
    >,
    InterfaceMethod<
      "Appends `capture` to the capture operands WITHOUT adding a shadowing "
      "block argument, segment-aware. Use when the block argument is added "
      "separately; `addCapture` adds both.",
      "void", "appendCaptureOperand", (ins "::mlir::Value":$capture),
      [{
        $_op.getCapturesMutable().append(capture);
      }]
    >,
    InterfaceMethod<
      "Appends `capture` as a new capture and returns its new shadowing "
      "block argument. Does not dedup; the capturing-closure canonicalizer "
      "does.",
      "::mlir::BlockArgument", "addCapture", (ins "::mlir::Value":$capture),
      [{
        ::mlir::BlockArgument arg = $_op.getBody().front().addArgument(
            capture.getType(), capture.getLoc());
        // Same segment-aware append as `appendCaptureOperand`; inlined here
        // because a default method cannot call another via `$_op` (a
        // default-only method is not a member of the concrete op).
        $_op.getCapturesMutable().append(capture);
        return arg;
      }]
    >,
    InterfaceMethod<
      "Erases the capture at `idx` along with its shadowing block argument.",
      "void", "eraseCaptureAt", (ins "unsigned":$idx),
      [{
        ::mlir::Block &body = $_op.getBody().front();
        unsigned offset = body.getNumArguments() - $_op.getCaptures().size();
        body.eraseArgument(offset + idx);
        $_op.getCapturesMutable().erase(idx);
      }]
    >,
  ];
}

def MAP_IterOpInterface : OpInterface<"IterOpInterface"> {
  let description = [{
    A MAP kernel: `map.iter.elementwise`, `map.iter.rowwise` or `map.iter.opaque`.
    Its body is isolated from above and starts with one block argument per
    input, followed by one per output.
  }];

  let cppNamespace = "::M::MAP";

  let methods = [
    InterfaceMethod<
      "Returns the non-chain inputs.",
      "::mlir::OperandRange", "getInputs", (ins),
      "return $_op.getInputs();"
    >,
    InterfaceMethod<
      "Returns the body block arguments shadowing getInputs(), one to one.",
      "::mlir::Block::BlockArgListType", "getInputBlockArgs", (ins),
      "return $_op.getInputBlockArgs();"
    >,
    InterfaceMethod<
      "Returns the body block arguments of the outputs.",
      "::mlir::Block::BlockArgListType", "getOutputBlockArgs", (ins),
      "return $_op.getOutputBlockArgs();"
    >,
    InterfaceMethod<
      "Inserts `vals` as inputs at `idx`, with their block arguments.",
      "void", "insertInputsAt",
      (ins "unsigned":$idx, "::mlir::ValueRange":$vals),
      "$_op.insertInputsAt(idx, vals);"
    >,
    InterfaceMethod<
      "Erases the inputs in `[idx, idx + len)`, with their block arguments.",
      "void", "eraseInputsAt", (ins "unsigned":$idx, "size_t":$len),
      "$_op.eraseInputsAt(idx, len);"
    >,
    InterfaceMethod<
      "Returns the input chain, or null.",
      "::mlir::Value", "getInputChain", (ins),
      "return $_op.getInputChain();"
    >,
    InterfaceMethod<
      "Returns the output chain, or null.",
      "::mlir::Value", "getOutputChain", (ins),
      "return $_op.getOutputChain();"
    >,
    InterfaceMethod<
      "Sets the input chain, adding the output chain if there was none.",
      "void", "setChain", (ins "::mlir::Value":$chain),
      "$_op.setChain(chain);"
    >,
    InterfaceMethod<
      "Returns the fusion provenance, or null.",
      "::mlir::Attribute", "getFusionInfoAttr", (ins),
      "return $_op.getFusionInfoAttr();"
    >,
    InterfaceMethod<
      "Sets the fusion provenance.",
      "void", "setFusionInfoAttr", (ins "::M::MOGG::FusionInfoAttr":$info),
      "$_op.setFusionInfoAttr(info);"
    >,
    InterfaceMethod<
      "Returns whether the kernel reads memory.",
      "bool", "getHasReadEffect", (ins),
      "return $_op.getHasReadEffect();"
    >,
    InterfaceMethod<
      "Sets whether the kernel reads memory.",
      "void", "setHasReadEffect", (ins "bool":$hasReadEffect),
      "$_op.setHasReadEffect(hasReadEffect);"
    >,
    InterfaceMethod<
      "Returns whether the kernel writes memory.",
      "bool", "getHasWriteEffect", (ins),
      "return $_op.getHasWriteEffect();"
    >,
    InterfaceMethod<
      "Returns how the runtime schedules the kernel.",
      "::M::MOGG::DispatchKind", "getDispatch", (ins),
      "return $_op.getDispatch();"
    >,
    InterfaceMethod<
      "Creates a kernel of this kind, shape, device, effects and dispatch "
      "over `inputs` and `chain`, with `resultTypes` and an empty body.",
      "::mlir::Operation *", "cloneEmpty",
      (ins "::mlir::OpBuilder &":$builder, "::mlir::TypeRange":$resultTypes,
           "::mlir::ValueRange":$inputs, "::mlir::Value":$chain),
      "return $_op.cloneEmpty(builder, resultTypes, inputs, chain);"
    >,
  ];

  let extraClassDeclaration = [{
    /// Merges duplicate inputs onto the first one's block argument and drops
    /// the rest. Returns whether anything changed.
    bool dedupeInputs(::mlir::RewriterBase &rewriter);
  }];
}

def MAP_StructuredIterOpInterface : OpInterface<"StructuredIterOpInterface"> {
  let description = [{
    A MAP kernel that runs its body over a shape: `map.iter.elementwise` or
    `map.iter.rowwise`. Its last body block argument is the index.
  }];

  let cppNamespace = "::M::MAP";

  let methods = [
    InterfaceMethod<
      "Returns the shape the body runs over.",
      "::M::MOSH::ShapeAttr", "getShape", (ins),
      "return $_op.getShape();"
    >,
    InterfaceMethod<
      "Returns the index block argument.",
      "::mlir::BlockArgument", "getIndexArg", (ins), [{}],
      "return $_op.getBody().front().getArguments().back();"
    >,
    InterfaceMethod<
      "Creates the closure that holds this kernel's body once outlined, with "
      "`captures` as its captures and an empty body.",
      "::M::MAP::CapturingFusionClosure", "createBodyClosure",
      (ins "::mlir::OpBuilder &":$builder, "::mlir::Location":$loc,
           "::mlir::ValueRange":$captures)
    >,
  ];

  let extraClassDeclaration = [{
    /// Rebuilds the kernel with the outputs in `kept`, in order, then one new
    /// output per `extraTypes`. A dropped output must have no uses, inside or
    /// outside the body.
    StructuredIterOpInterface rebuildWithOutputs(
        ::llvm::ArrayRef<unsigned> kept, ::mlir::TypeRange extraTypes,
        ::mlir::RewriterBase &rewriter);

    /// Drops each output nothing outside the kernel reads, with the stores
    /// that write it. An output the kernel reads back stays. Returns the
    /// rebuilt kernel, or this one when every output is read.
    StructuredIterOpInterface dropUnreadOutputs(::mlir::RewriterBase &rewriter);
  }];
}

def MAP_RowwiseOpInterface : OpInterface<"RowwiseOpInterface"> {
  let description = [{
    A rowwise kernel's row: `map.iter.rowwise` or its outlined form,
    `map.iter.rowwise.body`. Its body runs once per row of `getShape()` along
    `getAxis()`, at the row index `getRowArg()`.
  }];

  let cppNamespace = "::M::MAP";

  let methods = [
    InterfaceMethod<"Returns the shape the rows span.",
      "::M::MOSH::ShapeAttr", "getShape", (ins)>,
    InterfaceMethod<"Returns the reduced axis.", "int64_t", "getAxis", (ins)>,
    InterfaceMethod<"Returns the row index block argument.",
      "::mlir::BlockArgument", "getRowArg", (ins)>,
  ];
}

def MAP_RowwisePhaseOpInterface : OpInterface<"RowwisePhaseOpInterface"> {
  let description = [{
    A phase of a `map.iter.rowwise` row: a fold (`map.iter.reduce`), a
    per-element phase (`map.iter.map`) or a row cache (`map.iter.cache`). Its
    body runs once per element of the row, at the index in its only block
    argument.
  }];

  let cppNamespace = "::M::MAP";

  let methods = [
    InterfaceMethod<
      "Returns the element index block argument.",
      "::mlir::BlockArgument", "getIndexArg", (ins), [{}],
      "return $_op.getBody().front().getArgument(0);"
    >,
  ];

  let extraClassDeclaration = [{
    /// The cache the phase reads in place of the row's tile, or null.
    IterCacheOp getReadCache();

    /// The operations of this phase that compute `value`: its definition and,
    /// transitively, the definitions of its operands, up to `stopAt` and to
    /// values from outside the phase.
    ::llvm::SetVector<::mlir::Operation *>
    collectOperationsComputing(::mlir::Value value,
                               ::mlir::Value stopAt = nullptr);

    /// Clones the operations computing `value` at `builder`, with `index` in
    /// place of `from`, and returns the clone of `value`.
    ::mlir::Value cloneComputationAtIndex(::mlir::OpBuilder &builder,
                                          ::mlir::Value value,
                                          ::mlir::Value from,
                                          ::mlir::Value index);
  }];
}

def MAP_IndexTransformOpInterface : OpInterface<"IndexTransformOpInterface"> {
  let description = [{
    Common interface for ops that project a structured loop's own index into
    an index addressing a view of one of the loop's inputs (today:
    `map.index.slice`).
  }];
  let cppNamespace = "::M::MAP";

  let methods = [
    InterfaceMethod<
      "Returns the index operand this op transforms.",
      "::mlir::Value", "getIndex", (ins)
    >,
    InterfaceMethod<
      "Returns the shape the index this op produces addresses: its view's "
      "input shape.",
      "::M::MOSH::ShapeAttr", "getInShape", (ins), [{}],
      "return $_op.getSpec().getSignature().getIn();"
    >,
    InterfaceMethod<
      "Materializes this transform's hoisted strided view: a tensor of this "
      "transform's output shape that a load addresses with the loop's own "
      "untransformed index. `tensor` is the original load target or, when "
      "chained, an outer hop's hoisted view. This op still lives inside the "
      "closure, so its other operands (e.g. a slice's starts/stops/steps) may "
      "be capture block arguments; map each through `outerValues` before "
      "use.",
      "::mlir::Value", "createStridedView",
      (ins "::mlir::OpBuilder &":$builder, "::mlir::Value":$tensor,
           "const ::mlir::IRMapping &":$outerValues)
    >,
    InterfaceMethod<
      "Returns the spec's signature. For a load index, `getOut()` is the "
      "shape `getIndex()` addresses and `getIn()` the shape of the index it "
      "returns.",
      "::M::MAP::ViewSignatureAttr", "getSignature", (ins), [{}],
      "return $_op.getSpec().getSignature();"
    >,
    InterfaceMethod<
      "Returns whether `createStridedView` needs a contiguous `tensor`. Such a "
      "view is contiguous itself, so a chain of these views stays valid.",
      "bool", "requiresContiguousSource", (ins), [{}],
      "return false;"
    >,
    InterfaceMethod<
      "Returns whether the transform preserves the linear index of every "
      "element and the number of elements.",
      "bool", "preservesLinearIndex", (ins), [{}],
      "return false;"
    >,
    InterfaceMethod<
      [{Tracks which loop dimension each coordinate of an index is.

        `dims[k]` is the loop dimension coordinate `k` of `getIndex()` equals,
        or `kPinnedCoordinate` when the coordinate is always 0. Returns the
        same for the index this op produces, or nullopt when one of its
        coordinates isn't a single loop dimension (say, a reshape that merges
        two). For a loop over [M, N] and its index, dims = [0, 1]:

          broadcast [M, 1] -> [M, N]:  [0, kPinnedCoordinate]
          broadcast [N] -> [M, N]:     [1]
          transpose, perm [1, 0]:      [1, 0]

        With `axis`, a coordinate of loop dimension `axis` may also move
        along it and still report `axis`, as a slice along a row moves it.}],
      "std::optional<::llvm::SmallVector<int64_t>>", "mapLoopDims",
      (ins "::llvm::ArrayRef<int64_t>":$dims,
           "std::optional<int64_t>":$axis), [{}],
      "return std::nullopt;"
    >,
  ];

  let extraClassDeclaration = [{
    /// In `mapLoopDims`, a coordinate that is 0 for every element.
    static constexpr int64_t kPinnedCoordinate = -1;

    /// The loop dimension each coordinate of `index` is (see `mapLoopDims`),
    /// following the index transforms from `loopIdx`. Nullopt when one of them
    /// doesn't map loop dimensions.
    ///
    /// With `rowAxis`, the coordinate of loop dimension `rowAxis` may also
    /// move along it, through a slice or a concat select on it, and still
    /// reports that dimension. Pass it only when that coordinate's value
    /// doesn't matter, as for a read of a per-row value, whose broadcast pins
    /// it.
    static std::optional<::llvm::SmallVector<int64_t>>
    traceLoopDims(::mlir::Value index, ::mlir::Value loopIdx,
                  std::optional<int64_t> rowAxis = std::nullopt);
  }];
}

def MAP_SliceIndexOpInterface : OpInterface<"SliceIndexOpInterface"> {
  let description = [{
    Common interface for the index transforms of a slice view:
    `map.index.slice`, which reads its bounds from its operands, and
    `map.index.static.slice`, whose spec holds every start and step.
  }];
  let cppNamespace = "::M::MAP";

  let methods = [
    InterfaceMethod<
      "Returns the index operand this op transforms.",
      "::mlir::Value", "getIndex", (ins), "return $_op.getIndex();"
    >,
    InterfaceMethod<
      "Returns the slice's shapes and bounds.",
      "::M::MAP::SliceSpecAttr", "getSpec", (ins), "return $_op.getSpec();"
    >,
  ];
}

def MAP_DynamicShapeIndexOpInterface
    : OpInterface<"DynamicShapeIndexOpInterface"> {
  let description = [{
    Common interface for the index ops that read shapes at runtime when their
    spec is dynamic: `map.index.reshape`, `map.index.slice.select` and
    `map.index.concat.select`. A kernel body reads those shapes from kernel
    scope. In a functor body (a `map.iter.prologue` or `map.iter.epilogue`),
    where only a reshape can occur, the functor's lowering builds the shapes
    in kernel scope and threads them in as shape captures, without knowing
    the concrete op kind.
  }];
  let cppNamespace = "::M::MAP";

  let methods = [
    InterfaceMethod<
      "Returns the shapes this op reads at runtime, in the order its lowering "
      "takes them as `$dynamicShapes`, or none when every shape is static.",
      "::llvm::SmallVector<::M::MOSH::ShapeAttr>", "getDynamicShapes", (ins)
    >,
  ];
}

def MAP_StrideViewOpInterface : OpInterface<"StrideViewOpInterface"> {
  let description = [{
    Common interface for the hoisted stride views -- `map.index.slice.stride`,
    `map.index.static.slice.stride`, `map.index.broadcast.stride`,
    `map.index.reshape.stride`, `map.index.transpose.stride` -- the form
    `IndexTransformOpInterface::createStridedView` materializes. Each produces
    a tensor of its view's OUTPUT shape over storage it does not own.
  }];
  let cppNamespace = "::M::MAP";

  let methods = [
    InterfaceMethod<
      "Returns the tensor this view re-addresses. Nothing is copied, so the "
      "result holds the same elements as the view, only differently indexed.",
      "::mlir::Value", "getViewedTensor", (ins),
      "return $_op.getInput();"
    >,
  ];
}

def MAP_FlattenableOpInterface : OpInterface<"FlattenableOpInterface"> {
  let description = [{
    An op `map-flatten-shapes` has to understand to merge the dims of the kernel
    it is in, or of the views the kernel reads: a select in a kernel body, a
    strided view of a kernel's tensor, or an index op. In an epilogue,
    `map.index.reshape` merges its in-shape, the shape the epilogue's
    tensors are read in.

    An op without the interface that computes an index (see `computesIndex`)
    keeps its loop from being flattened.
  }];

  let cppNamespace = "::M::MAP";

  let methods = [
    InterfaceMethod<
      "Clears `merges[d]` for each pair of loop dims (d, d+1) this op needs "
      "kept apart. By default every pair stays apart: an op that takes a "
      "merge says so, so implementing the interface for its layout alone "
      "never lets a loop it is in merge dims it doesn't rewrite.",
      "void", "canFlattenDims", (ins "::llvm::MutableArrayRef<bool>":$merges),
      [{}], [{ ::llvm::fill(merges, false); }]
    >,
    InterfaceMethod<
      "Rewrites the op for the driver's groups. Called only for groups "
      "`canFlattenDims` allows, so it can't fail.",
      "void", "flatten", (ins "::M::MAP::FlattenDriver &":$driver),
      [{}], [{ return; }]
    >,
    InterfaceMethod<
      "The layout of this view, given its input's (nullopt when the input's "
      "is unknown); nullopt when it can't be told.",
      "std::optional<::M::MAP::Layout>", "getOutputLayout",
      (ins "std::optional<::M::MAP::Layout>":$inputLayout),
      [{}], [{ return std::nullopt; }]
    >,
  ];
}

def MAP_MaxSimdWidthInterface : OpInterface<"MaxSimdWidthInterface"> {
  let description = [{
    An op in a fused kernel body (`map.iter.elementwise.body` or
    `map.iter.rowwise.body`) that limits the SIMD width the kernel may run at,
    or whose regions see an index other than the kernel's own.

    `getMaxSimdWidth` returns a SIMD width, a number every width must divide
    (see `MAP::GCDAttr`), for the op and everything nested in its regions,
    stated for the index the op itself sees; null means no limit. An op
    implementing the interface vouches for
    its regions' index arguments: it translates what its regions require into
    its own index. The default is right for an op whose regions see the same
    innermost coordinate as its own index, and that limits nothing itself. An
    index op implementing it vouches for its result the same way.

    Every other index in a kernel body, an op's index result or the index
    argument of a region of an op without the interface, is index computation
    the width inference can't follow, and limits the width to 1 (see
    `MaxSimdWidthInterface::ofRegion`).
  }];

  let cppNamespace = "::M::MAP";

  let methods = [
    InterfaceMethod<
      "Returns a number every SIMD width must divide, null for no limit.",
      "::mlir::TypedAttr", "getMaxSimdWidth", (ins),
      [{}], [{
        ::llvm::SmallVector<::mlir::TypedAttr> widths;
        for (::mlir::Region &region : $_op->getRegions())
          widths.push_back(
              ::M::MAP::MaxSimdWidthInterface::ofRegion(region));
        return ::M::MAP::GCDAttr::getSimplified($_op->getContext(), widths);
      }]
    >,
  ];

  let extraClassDeclaration = [{
    /// The SIMD width `region`'s ops need, stated for `region`'s own index:
    /// the GCD of what each op implements the interface for requires, and 1
    /// for index computation the width inference can't follow. Null for no
    /// limit; not in normal form.
    static ::mlir::TypedAttr ofRegion(::mlir::Region &region);
  }];
}

#endif // GENERICML_GRAPHCOMPILER_MAPDIALECT_MAPOPINTERFACES_TD
