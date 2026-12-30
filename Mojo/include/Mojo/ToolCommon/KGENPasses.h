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

#ifndef KGEN_TOOLCOMMON_KGENPASSES_H
#define KGEN_TOOLCOMMON_KGENPASSES_H

#include "Mojo/KGENDialect/KGENUtils.h"
#include "Mojo/ToolCommon/CompilationOptions.h"
#include "Support/ADT/DenseStringMap.h"
#include "Support/LLVMForwardDecls.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassOptions.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/SmallSet.h"

#include <optional>

//===----------------------------------------------------------------------===//
// Forward Declarations
//===----------------------------------------------------------------------===//

class MlirOperation;
class MlirRewriterBase;

namespace mlir {
class ModuleOp;
class OpPassManager;
namespace index {
class IndexDialect;
} // namespace index
namespace LLVM {
class LLVMDialect;
class LLVMFuncOp;
} // namespace LLVM
} // namespace mlir

namespace M {
class TargetInfoAttr;
class MDialect;

namespace HLCF {
class HLCFDialect;
} // namespace HLCF

namespace AsyncRT {
class CPUDevice;
} // namespace AsyncRT

namespace KGEN {
class KGENCallOpInterface;
class KGENDialect;
class FuncOp;
class GeneratorOp;
class FuncSymbolAttr;
struct ExportedSymbol;

namespace POP {
class POPDialect;
} // namespace POP

//===----------------------------------------------------------------------===//
// Shared Enums
//===----------------------------------------------------------------------===//

/// Policy for when to update debug info while inlining.
///
/// When compiling with debug info, an op's location is tagged with a source
/// scope (e.g. function scope). This needs to be updated when the op is inlined
/// into another function (with a different scope).
enum class InlinerDebugInfoUpdateTime {
  // Update debug info for each inlined function immediately after it is
  // inlined. More costly, but allows for more optimization while inlining.
  kImmediate,
  // Update debug info after all inlining is done. This requires tagging
  // each inlined scope with an attribute during inlining, and looking for the
  // tag at the end to update debug scopes.
  kDeferred,
  // Never update debug info. This is only legal when compiling without any
  // debug info.
  kNever
};

//===----------------------------------------------------------------------===//
// Generated Pass Classes and Registration
//===----------------------------------------------------------------------===//

#define GEN_PASS_DECL
#define GEN_PASS_REGISTRATION
#pragma GCC visibility push(default)
#include "Mojo/KGENPasses.h.inc"
#pragma GCC visibility pop

/// Register all passes with default options.
void registerDefaultKGENPasses(const std::string &cacheBaseExtra);

//===----------------------------------------------------------------------===//
// Lowering to Arith
//
// Scalar values and arithmetic. Independent of the control-flow lowering
// below, which only borrows the type converter.
//===----------------------------------------------------------------------===//

/// `KGENDType` → builtin MLIR element type. `nullopt` if unsupported.
std::optional<mlir::Type> dtypeToBuiltin(mlir::MLIRContext *ctx,
                                         KGENDType dtype);

/// Maps `!pop.scalar<T>` to its builtin type and bridges values whose
/// producer and consumer are lowered by different passes with
/// `unrealized_conversion_cast`s, which fold once both sides are converted.
/// A target extends it with its own conversions for the SIMD forms. Both
/// lowerings here use it.
class POPScalarTypeConverter : public mlir::TypeConverter {
public:
  explicit POPScalarTypeConverter(mlir::MLIRContext *ctx);
};

/// Patterns lowering scalar `kgen.param.constant` and the scalar POP arith,
/// compare, select, and builtin-cast ops to `arith`/`index`.
void populateKGENToArithConversionPatterns(const mlir::TypeConverter &converter,
                                           mlir::RewritePatternSet &patterns);

//===----------------------------------------------------------------------===//
// Lowering to SCF
//
// Structured control flow. Values crossing a region boundary are bridged with
// the type converter above.
//===----------------------------------------------------------------------===//

/// Patterns lowering `hlcf.for` and its yield to `scf.for`.
void populateHLCFForToSCFConversionPatterns(
    const mlir::TypeConverter &converter, mlir::RewritePatternSet &patterns);

/// Patterns lowering all HLCF structured control flow (`for`, `if`, `switch`,
/// `loop`, and their terminators) to SCF. `hlcf.return` is left for the
/// function conversion.
void populateHLCFToSCFConversionPatterns(const mlir::TypeConverter &converter,
                                         mlir::RewritePatternSet &patterns);

//===----------------------------------------------------------------------===//
// Elaborator
//===----------------------------------------------------------------------===//

/// This struct represents the result of a cross-device compilation.
struct CrossDeviceFunction {
  /// The compiled cross-device function contents, which can be assembly, object
  /// code, or something else.
  StringAttr contents;
};

struct OffloadInfo {
  struct KernelInfo {
    StringAttr name;
    uint64_t kernelId;
    llvm::SmallSet<EmitAs, 4> emissionKinds;
    /// The source-level name of the kernel function (e.g. "add_one_kernel"),
    /// used to name the GPU ASM output file when --emit=asm is requested.
    /// Not set when the source name could not be determined.
    std::optional<StringAttr> sourceName;
    /// The location of the `kgen.compile_offload` op that requested this
    /// kernel, wrapped in the host call sites of one call path that reached
    /// it. Null when not recorded.
    mlir::LocationAttr launchLoc;
  };

  struct Group {
    using SymbolInfo = llvm::MapVector<FuncSymbolAttr, KernelInfo>;

    uint64_t numKernels = 0;
    ExportMap exportedSymbols;
    llvm::MapVector<Operation *, SymbolInfo> symbols;
    /// The compile-only emission options string (from `emission_option` on the
    /// `kgen.compile_offload` op). Used to drive `parseEmissionOptions` and
    /// `resetEmissionOptions`.
    std::string emissionOptions;
    /// Extra options forwarded to `CompilationOptions::emissionLinkOptions`
    /// during kernel compilation. Corresponds to `emission_link_option` on the
    /// `kgen.compile_offload` op.
    std::string emissionLinkOptions;
    /// The `target_attrs` dictionary every offload in this group carries; null
    /// when they carry none. Group-scoped rather than per-kernel because the
    /// group key includes it, so a group cannot mix dictionaries. Stamped onto
    /// each sliced clone in `compileOffloads`.
    mlir::DictionaryAttr targetAttrs;
    /// The target with `opaque_plugin` references rewritten to generator
    /// references, so they resolve against the sliced module. Null when the
    /// target carries no payload.
    TargetInfoAttr slicedTarget;
  };

  /// Groups are keyed by `makeOffloadGroupKey`, so kernels differing in any
  /// input the sliced module bakes in -- emission options, or the
  /// `target_attrs` launch metadata -- are compiled separately.
  using EmissionOptionsGroup = llvm::MapVector<std::string, Group>;
  EmissionOptionsGroup groups;
};

struct OffloadCompilationResult {
  DenseMap<EmitAs, StringAttr> contents;

  /// Hashed module name based on contents.
  DenseMap<EmitAs, StringAttr> moduleNames;
};

using EmissionOptions = ArrayRef<StringRef>;
/// Function to slice and compile the generator to assembly with the provided
/// input parameters and target. The expected mangled name of the generate is
/// passed to be used as the entry point.
using ElaboratorCompileAsmFn = ErrorOr<CrossDeviceFunction> (*)(
    GeneratorOp, FuncSymbolAttr, StringAttr, const SymbolTable &,
    TargetInfoAttr, EmitAs, EmissionOptions, CompilationOptions,
    ElaborateGeneratorsOptions);

/// Function to prepare slice and compile the generator to its offload target
/// with the provided input parameters and target. The actual compilation
/// will happen later when all generators for the same target are collected and
/// will be compiled together.
/// The expected mangled name of the generate is passed to be used
/// as the entry point.

using ElaboratorCompileOffloadRetType = ErrorOr<DenseMap<
    TargetInfoAttr,
    llvm::DenseMap<std::string, DenseMap<uint64_t, OffloadCompilationResult>>>>;

using ElaboratorCompileOffloadFn = ElaboratorCompileOffloadRetType (*)(
    ModuleOp module,
    llvm::MapVector<TargetInfoAttr, OffloadInfo> &targetOffloadInfos,
    const SymbolTable &, CompilationOptions, ElaborateGeneratorsOptions);

/// Create an instance of the elaborator pass that captures all of the
/// referenced include files.
std::unique_ptr<mlir::Pass>
createElaborateGenerators(TargetInfoAttr target,
                          const ElaborateGeneratorsOptions &elabOpts = {},
                          const CompilationOptions &options = {},
                          ElaboratorCompileAsmFn compileAsmFn = {},
                          ElaboratorCompileOffloadFn compileOffloadFn = {});

//===----------------------------------------------------------------------===//
// Inlining
//===----------------------------------------------------------------------===//

/// Create an AutomaticInline pass with a function pass pipeline to run.
std::unique_ptr<mlir::Pass> createAutomaticInline(
    const AutomaticInlineOptions &options = {},
    std::function<void(mlir::OpPassManager &)> buildFuncPasses = {});

/// Create a ForceAlwaysInline pass. `onAnnotated` is invoked for each function
/// that carried non-automatic inline level.
std::unique_ptr<mlir::Pass>
createForceAlwaysInline(std::function<void(KGEN::FuncOp)> onAnnotated);

//===----------------------------------------------------------------------===//
// DecomposeFunctionArguments
//===----------------------------------------------------------------------===//

/// One flattened leaf of a decomposed argument: a position that becomes an
/// argument of its own. `{i32, {f32, f32}}` gives `[0]`, `[1, 0]`, `[1, 1]`.
struct DecomposedArgLeaf {
  mlir::Type type;
  /// `struct.extract` index path from the original argument to this leaf.
  llvm::SmallVector<unsigned> path;
  /// The leaf's `fnArgAttrs` entry; may be null.
  mlir::DictionaryAttr argAttrs;
  /// The leaf's calling convention; unset inherits the original argument's.
  std::optional<ArgConvention> convention;
};

/// Decides which arguments `DecomposeFunctionArguments` flattens and what
/// each surviving leaf's attributes and convention are. All decomposition
/// policy lives behind this interface; the pass only knows how to rewrite a
/// function's signature, entry block and body once told which leaves
/// survive a given argument.
class FunctionArgumentDecompositionPolicy {
public:
  virtual ~FunctionArgumentDecompositionPolicy() = default;

  /// Plans argument `argIdx` (of type `argType`) of `func`. Returns
  /// - `std::nullopt` to leave the argument untouched, or the leaves it
  ///   flattens to (an empty list drops the whole argument).
  /// - `failure()` for a policy violation the implementation has already
  ///   diagnosed on `func`.
  /// - vector of decomposed leaves otherwise
  virtual mlir::FailureOr<std::optional<llvm::SmallVector<DecomposedArgLeaf>>>
  planArgument(FuncOp func, unsigned argIdx, mlir::Type argType) = 0;

  /// Plans result `resIdx` (of type `resType`) of `func` the same way; only
  /// each leaf's type and path are used, as in `DecomposedArgLeaf`. The
  /// default leaves results alone.
  virtual mlir::FailureOr<std::optional<llvm::SmallVector<DecomposedArgLeaf>>>
  planResult(FuncOp func, unsigned resIdx, mlir::Type resType);
};

/// Default policy: flattens every `kgen.struct` argument unconditionally,
/// with no per-leaf attributes and inherited conventions. A pointer-typed
/// field becomes a leaf as-is rather than being dereferenced.
std::unique_ptr<FunctionArgumentDecompositionPolicy>
createAlwaysDecomposeStructPolicy();

/// Flattens `kgen.struct` arguments of every `kgen.func` into the leaves a
/// `FunctionArgumentDecompositionPolicy` names. A leaf may stay a pointer,
/// so a body use may narrow past a leaf or stop short of one; the former is
/// re-rooted on the leaf, the latter rebuilt via `struct.create`. A gap in
/// the policy's leaf coverage or a `pop.store` through a decomposed pointer
/// is an error. Surviving `kgen.call`s to a decomposed callee are rewritten.
///
/// A changed function gets `kgen.decomposed_arg_map`: one `DenseI32ArrayAttr`
/// `[newStart, newLength, wasDecomposed]` per original argument, so a target
/// pass can remap old-arg-indexed metadata.
///
/// The generated `createDecomposeFunctionArguments()` uses the default
/// policy; a target plugs its own scheme into its pipeline through this one.
std::unique_ptr<mlir::Pass> createDecomposeFunctionArguments(
    std::unique_ptr<FunctionArgumentDecompositionPolicy> policy);

/// Function attribute `DecomposeFunctionArguments` sets on a changed
/// function; see `createDecomposeFunctionArguments` for the format.
inline constexpr llvm::StringLiteral kDecomposedArgMapAttrName =
    "kgen.decomposed_arg_map";

//===----------------------------------------------------------------------===//
// ReorderParamOps
//===----------------------------------------------------------------------===//

/// Create ReorderParamOps pass with verifier disabled or not.
std::unique_ptr<mlir::Pass> createReorderParamOps(bool disableVerifier);

//===----------------------------------------------------------------------===//
// TargetSpecificLLVMLowering
//===----------------------------------------------------------------------===//
//
// The `createTargetSpecificLLVMLowering()` factory is generated from the
// tablegen pass definition (see `KGENPasses.td`); no manual declaration is
// needed here.

//===----------------------------------------------------------------------===//
// LowerToLLVMPipeline
//===----------------------------------------------------------------------===//
/// Options for the KGEN to LLVM pipeline.
struct LowerToLLVMOptions
    : public mlir::PassPipelineOptions<LowerToLLVMOptions> {
  LowerToLLVMOptions(
      unsigned optLevel = 3,
      DebugInfo::EmissionKind diLevel = DebugInfo::EmissionKind::None,
      std::optional<CompilationOptions::DebugAtLevel> diAtLevel = std::nullopt,
      llvm::dwarf::SourceLanguage diLanguage = llvm::dwarf::DW_LANG_Mojo) {
    optimizationLevel = optLevel;
    debugInfoLevel = diLevel;
    if (diAtLevel)
      debugAtLevel = *diAtLevel;
    debugInfoLanguage = diLanguage;
  }

  Option<unsigned> optimizationLevel{
      *this, "optimization-level",
      llvm::cl::desc("The level of optimization to use"), llvm::cl::init(3)};

  Option<DebugInfo::EmissionKind> debugInfoLevel{
      *this, "debug-level",
      llvm::cl::desc("The level of debug info to use during compilation"),
      llvm::cl::values(
          clEnumValN(DebugInfo::EmissionKind::None, "none",
                     "Disable all debug info."),
          clEnumValN(DebugInfo::EmissionKind::LineTablesOnly, "line-tables",
                     "Only generate debug info for line number tables."),
          clEnumValN(DebugInfo::EmissionKind::Full, "full",
                     "Generate full debug info.")),
      llvm::cl::init(DebugInfo::EmissionKind::None)};

  Option<CompilationOptions::DebugAtLevel> debugAtLevel{
      *this, "debug-at",
      llvm::cl::desc("The abstraction level to generate debug info at"),
      llvm::cl::values(clEnumValN(KGEN::CompilationOptions::kDebugAtLLVM,
                                  "llvm",
                                  "Generate debug info for the LLVM level."))};

  Option<llvm::dwarf::SourceLanguage> debugInfoLanguage{
      *this, "debug-info-language",
      llvm::cl::desc("The DWARF language to specify in the debug info. "
                     "Either `C` or `Mojo`. Defaults to `Mojo`."),
      llvm::cl::values(
          clEnumValN(llvm::dwarf::DW_LANG_C, "C", "C language."),
          clEnumValN(llvm::dwarf::DW_LANG_Mojo, "Mojo", "Mojo language")),
      llvm::cl::init(llvm::dwarf::DW_LANG_Mojo)};

  Option<std::string> globalCtorFnName{
      *this, "global-ctor-fn-name",
      llvm::cl::desc("The name of the global init function in JIT mode."),
      llvm::cl::init("kgenGlobalCtor")};

  Option<std::string> globalDtorFnName{
      *this, "global-dtor-fn-name",
      llvm::cl::desc("The name of the global deinit function in JIT mode"),
      llvm::cl::init("kgenGlobalDtor")};

  Option<bool> inlinePrecompiledMLIR{
      *this, "inline-precompiled-mlir",
      llvm::cl::desc("Inline precompiled MLIR conversion snippets in place "
                     "instead of emitting a call to them."),
      llvm::cl::init(true)};
};

/// Register the lower to LLVM pipeline.
void registerLowerToLLVMPipeline();

/// Utils for emission options.
ErrorOrSuccess parseEmissionOptions(EmissionOptions emissionOptions);
ErrorOrSuccess resetEmissionOptions(EmissionOptions emissionOptions);

} // namespace KGEN
} // namespace M

#endif // KGEN_TOOLCOMMON_KGENPASSES_H
