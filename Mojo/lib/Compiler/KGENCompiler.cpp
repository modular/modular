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

#include "Mojo/Compiler/KGENCompiler.h"
#include "AsyncRT/CompilerSupport/Context.h"
#include "AsyncRT/Runtime/Algorithms.h"
#include "AsyncRT/Runtime/CPUDevice.h"
#include "Mojo/Compiler/ObjectCompiler.h"
#include "Mojo/Compiler/SaveAsmOutput.h"
#include "Mojo/Compiler/Target/TargetBackend.h"
#include "Mojo/ExecutionEngine/JIT/StaticArchiveLayer.h"
#include "Mojo/HLCFDialect/HLCFOps.h"
#include "Mojo/KGENDialect/KGENDialect.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/POPDialect/POPOps.h"
#include "Mojo/Support/BuildInfo.h"
#include "Mojo/Support/CompilerProfiling.h"
#include "Mojo/Support/Constants.h"
#include "Mojo/Support/NameMangling.h"
#include "Mojo/ToolCommon/Debug.h"
#include "Mojo/ToolCommon/KGENPasses.h"
#include "Mojo/ToolCommon/PipelineTiming.h"
#include "Mojo/TransformUtils/SlicingUtils.h"
#include "ObjectCompiler/KGENToLLVMPipeline.h"
#include "Pipeline/Pipeline.h"
#include "Support/ADT/DenseStringMap.h"
#include "Support/Compiler/BytecodeReaderWriter.h"
#include "Support/Compiler/TimeProfilerTimingManager.h"
#include "Support/Config.h"
#include "Support/Context.h"
#include "Support/DebugInfoDialect/Transforms/Passes.h"
#include "Target/TargetTraits.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Rewrite.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/EndianStream.h"
#include "llvm/Support/LibraryOptionsContext.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Triple.h"

#include "xxh3.h"
#include "xxhash.h"

#define DEBUG_TYPE "kgen-compiler"
#define KGEN_DEBUG_TYPE "kgen-compiler"

using namespace M;
using namespace KGEN;
using M::HLCF::ReturnOp;
using M::HLCF::UnreachableOp;

//===----------------------------------------------------------------------===//
// compileElaboratorAsm
//===----------------------------------------------------------------------===//

/// Record `launchLoc` on `root` so that the elaborator reports an error in
/// `root` as called from `launchLoc`.
static void setOffloadLaunchLoc(GeneratorOp root, LocationAttr launchLoc) {
  if (launchLoc)
    root->setAttr(CompileOffloadOp::getLaunchLocAttrName(), launchLoc);
}

/// Generate a stub function that calls into the sliced function with input
/// parameters, then rename it to match the expected symbol name and export it
/// This is how compilation is rooted at instantiations of parametric functions.
static GeneratorOp
generateInstantiateStub(GeneratorOp func, FuncSymbolAttr symbol,
                        StringAttr name, IRMapping &mapping,
                        SymbolTable *symtab = nullptr,
                        std::optional<uint64_t> kernelId = std::nullopt) {

  GeneratorOp sliced = cast<GeneratorOp>(mapping.lookup(func));
  ImplicitLocOpBuilder b(func.getLoc(), OpBuilder(sliced));
  StringAttr stubName = b.getStringAttr(name.getValue() + "_asm_stub");
  FuncType sigBase = symbol.getType();
  auto sigGen = FuncTypeGeneratorType::get(/*inputParamTypes=*/{}, sigBase,
                                           /*metadata=*/nullptr);

  // Build debuginfo for the stub if requested.
  if (auto sp = func.getSubprogramScope()) {
    // The original DISubroutineType for the subprogram may contain parameter
    // references that are no longer in scope in the stub. Re-create a
    // DISubroutineType from the concretized signature of the stub (this is ok
    // since the stub is a compiler-synthesized function).
    auto stubSourceName =
        DebugInfo::SourceNameAttr::get("asm_stub", sp.getSourceName());
    FunctionType stubFuncType = sigBase.getValues();
    DebugInfo::DIUnresolvedMLIRType (*mapToDIUnresolvedType)(Type) =
        &DebugInfo::DIUnresolvedMLIRType::get;
    auto stubSp = DebugInfo::DISubprogramAttr::get(
        sp.getCompileUnit(), sp.getScope(), stubSourceName, stubName,
        sp.getFile(), sp.getLine(), sp.getScopeLine(), sp.getSubprogramFlags(),
        DebugInfo::DISubroutineType::get(
            func.getContext(),
            SmallVector<DebugInfo::DIType>(
                map_range(stubFuncType.getInputs(), mapToDIUnresolvedType)),
            SmallVector<DebugInfo::DIType>(
                map_range(stubFuncType.getResults(), mapToDIUnresolvedType))));
    DebugInfo::DIAttrTypeReplacer replacer;
    replacer.addReplacement(
        [stubSp](DebugInfo::DISubprogramAttr) { return stubSp; });
    b.setLoc(cast<LocationAttr>(replacer.replace(b.getLoc())));
  }

  auto linkageNameAttr = sliced.getLinkageNameAttr();

  sliced.setNotExported();
  sliced.setInlineLevelAttr(
      getInlineLevelAttr(sliced.getContext(), InlineLevel::Always));
  if (symtab) {
    // Clone first so the original retains its linkage name for any subsequent
    // stubs generated from the same generator (e.g. two instantiations of the
    // same kernel with different type parameters).
    sliced = sliced.clone();
    symtab->insert(sliced);
  }
  sliced.setSymNameAttr(stubName);
  if (linkageNameAttr)
    sliced.removeLinkageNameAttr();

  auto wrapper = GeneratorOp::create(b, name, sigGen);
  wrapper.setExported();

  // Transfer the sliced function's linkage name onto the wrapper.
  if (linkageNameAttr)
    wrapper.setLinkageNameAttr(linkageNameAttr);

  // The wrapper becomes the kernel entry the backend compiles; carry the
  // offload target-attribute dictionary along so it stays readable there.
  if (auto targetAttrs = sliced->getDiscardableAttr(
          CompileOffloadOp::getTargetAttrsForwardedAttrName())) {
    wrapper->setAttr(CompileOffloadOp::getTargetAttrsForwardedAttrName(),
                     targetAttrs);
  }

  SmallVector<Attribute> attrsArray =
      llvm::to_vector(sliced.getFnAttrsAttr().getValue());
  if (kernelId) {
    attrsArray.push_back(
        StringAttr::get(sliced->getContext(), "kgen.offload.kernelid"));
    attrsArray.push_back(b.getIndexAttr(*kernelId));
  }
  wrapper.setFnAttrsAttr(ArrayAttr::get(sliced.getContext(), attrsArray));
  wrapper.setFnArgAttrsAttr(sliced.getFnArgAttrsAttr());
  Block *entry =
      b.createBlock(&wrapper.getBodyRegion(), {}, sigBase.getArguments(),
                    llvm::map_to_vector(sliced.getArguments(),
                                        [](Value v) { return v.getLoc(); }));

  // Re-declare the captured parameter values.
  for (auto [decl, value] :
       llvm::zip(sliced.getInputParams(), symbol.getParamValues()))
    ParamDeclareOp::create(b, decl, value);

  auto call = CallOp::create(
      b,
      FuncSymbolGenerator::get(sigGen.getInputParamTypes(),
                               FuncSymbolAttr::get(stubName, symbol.getType(),
                                                   symbol.getParamValues()),
                               sigGen.getParamListAttrs()),
      entry->getArguments());
  ReturnOp::create(b, call.getResults());
  return wrapper;
}

// Appends the target's post-elaboration pipeline, or the default one when the
// target has none.
static void buildPostElaborationPipeline(mlir::PassManager &pm,
                                         TargetInfoAttr target,
                                         const CompilationOptions &options) {
  ErrorOr<const TargetBackend *> backendOr =
      TargetBackendRegistry::get().lookup(target.getTriple());

  // Every target needs its `pop.var_alloc`s lowered, and before anything could
  // promote one to registers, so this runs ahead of a target's own pipeline.
  LowerVarAllocsOptions varAllocOptions;
  if (!backendOr.isError()) {
    if (std::optional<unsigned> shared =
            (*backendOr)->sharedMemoryAddressSpace())
      varAllocOptions.sharedAddressSpace = *shared;
  }
  ErrorOr<const TargetTraits *> traitsOr =
      TargetTraitsRegistry::get().lookup(target.getTriple());
  if (!traitsOr.isError()) {
    if (std::optional<unsigned> stack =
            (*traitsOr)->requiredStackAllocationAddressSpace())
      varAllocOptions.stackAddressSpace = *stack;
  }
  pm.addPass(createLowerVarAllocs(varAllocOptions));

  if (!backendOr.isError() &&
      (*backendOr)->buildPostElaborationPipeline(pm, options))
    return;
  buildPostElaborationPipeline(pm, options);
}

/// Find a FuncOp in the module by its kgen.offload.kernelid LLVM metadata.
/// Returns nullptr if no function with the given kernel ID is found.
static FuncOp findFuncByKernelId(ModuleOp module, uint64_t kernelId) {
  for (auto func : module.getOps<FuncOp>()) {
    if (auto meta = func.getFnAttrs()) {
      if (auto idAttr = meta.get("kgen.offload.kernelid")) {
        if (cast<IntegerAttr>(idAttr).getInt() ==
            static_cast<int64_t>(kernelId))
          return func;
      }
    }
  }
  return {};
}

static StringAttr getXXH3Hash(StringAttr strAttr) {
  XXH128_hash_t hash = XXH3_128bits(strAttr.data(), strAttr.size());
  StringRef hashStr(llvm::bit_cast<char *>(&hash), sizeof(XXH128_hash_t));
  return StringAttr::get(llvm::toHex(hashStr, true),
                         StringType::get(strAttr.getContext()));
}

static ElaboratorCompileOffloadRetType compileOffloads(
    ModuleOp theModule,
    llvm::MapVector<TargetInfoAttr, OffloadInfo> &targetOffloadInfos,
    const SymbolTable &symtab, CompilationOptions compilationOptions,
    ElaborateGeneratorsOptions elabOptions);

static ErrorOr<CrossDeviceFunction>
compileElaboratorAsm(GeneratorOp func, FuncSymbolAttr symbol, StringAttr name,
                     const SymbolTable &symtab, TargetInfoAttr target,
                     EmitAs emissionKind, EmissionOptions emissionOptions,
                     CompilationOptions compilationOptions,
                     ElaborateGeneratorsOptions elaboratorOptions);

static ErrorOr<OffloadCompilationResult> compileElaboratorKernel(
    GeneratorOp func, FuncSymbolAttr symbol, StringAttr name,
    LocationAttr launchLoc, const SymbolTable &symtab, TargetInfoAttr target,
    ArrayRef<EmitAs> emissionKinds, EmissionOptions emissionOptions,
    CompilationOptions compilationOptions,
    ElaborateGeneratorsOptions elaboratorOptions,
    llvm::StringMap<int> &nameCountMap,
    SmallVectorImpl<NamedAttribute> &pendingWrites);

/// Given the pre-elaboration function `func` belonging to a module with the
/// symbol table `symtab`, slice out a standalone module rooted at `func`,
/// elaborate it, and compile it for `target`.
static ErrorOr<StringAttr> compileStandaloneKernel(
    GeneratorOp func, FuncSymbolAttr symbol, StringAttr name,
    const SymbolTable &symtab, TargetInfoAttr target, EmitAs emissionKind,
    EmissionOptions emissionOptions, CompilationOptions compilationOptions,
    ElaborateGeneratorsOptions elaboratorOptions, LocationAttr launchLoc = {}) {
  // Configure the compilation options given the new target.
  compilationOptions.targetTriple = target.getTripleStr();
  compilationOptions.targetCpu = target.getArch();
  compilationOptions.targetFeatures = target.getFeatures();
  compilationOptions.targetAbi = target.getAbi();
  if (compilationOptions.targetAccelerator.empty()) {
#if MLRT_ACCELERATOR_SUPPORT
    compilationOptions.targetAccelerator =
        Driver::Device::getAcceleratorArchOrEmpty();
#endif
  }
  compilationOptions.relocModel = target.getRelocationModel();
  StringRef targetDataLayout = target.getDataLayout().toString();
  if (!targetDataLayout.empty())
    compilationOptions.targetDataLayout = targetDataLayout;

  // The target machine and the pass pipeline read the intercepted options as
  // `compilationOptions` fields, so set the fields before creating them.
  if (ErrorOrSuccess applied =
          applyInterceptedEmissionOptions(emissionOptions, compilationOptions);
      applied.isError())
    return applied.takeError();
  SmallVector<StringRef> clEmissionOptions;
  llvm::copy_if(
      emissionOptions, std::back_inserter(clEmissionOptions),
      [](StringRef item) { return !isInterceptedEmissionOption(item); });

  // Initialize the object compiler.
  PassManagerConfigOptions pmOptions;
  pmOptions.applyPassManagerCLOptions = true; // enable print options
  ErrorOr<std::unique_ptr<ObjectCompiler>> compilerOr = ObjectCompiler::create(
      kMojoCacheBaseDirName, compilationOptions, /*isJIT=*/
      false, *target.getContext(), pmOptions);

  if (compilerOr.isError())
    return compilerOr.takeError();

  std::unique_ptr<ObjectCompiler> compiler = compilerOr.takeValue();

  // A backend that owns offload lowering drives its own lower+emit and needs
  // no LLVM TargetMachine.
  ErrorOr<const TargetBackend *> backendOr =
      TargetBackendRegistry::get().lookup(target.getTriple());
  const TargetBackend *backend = backendOr.isError() ? nullptr : *backendOr;
  bool backendOwnsOffload = backend && backend->ownsOffloadLowering();

  std::unique_ptr<llvm::TargetMachine> tm;
  if (!backendOwnsOffload) {
    ErrorOr<std::unique_ptr<llvm::TargetMachine>> tmOr =
        createTargetMachine(compilationOptions, /*isJIT=*/false);
    if (tmOr.isError())
      return tmOr.takeError();
    tm = tmOr.takeValue();
  }

  // Slice out a pre-elaboration module for the new target to compile for.
  ExportMap exportedSymbols;
  exportedSymbols.insert({func.getSymNameAttr(), ExportKind::Exported});
  // Make sure to slice out anything referenced in the input parameters. When
  // generator references are instantiated in the standalone module, they are
  // instantiated with the new target. Mirrors the per-kind handlers in
  // `Elaborator::bundleCompileOffloadOp` so a per-kernel offload slice
  // exports the same dependency set as the bundled-offload slice.
  mlir::AttrTypeWalker walker;
  walker.addWalk([&](FuncSymbolAttr ref) {
    exportedSymbols.insert(
        {ref.getSymbol().getRootReference(), ExportKind::NotExported});
  });
  // Only generator references are exported: `bundleCompileOffloadOp` upgrades
  // every type instance reference to the generator that defines it before it
  // records the symbol, because the slicer cannot slice a
  // `kgen.struct.instance` (it does not implement `ExportInterface`).
  walker.addWalk([&](TypeGeneratorRefAttr ref) {
    exportedSymbols.insert(
        {ref.getSymbol().getRootReference(), ExportKind::NotExported});
  });
  for (TypedAttr attr : symbol.getParamValues())
    walker.walk(attr);
  // No parameter reaches a struct that only `opaque_plugin` references.
  // `bundleCompileOffloadOp` rewrote them to generator references,
  // which the walker exports.
  if (TypedAttr plugin = target.getOpaquePlugin())
    walker.walk(plugin);

  IRMapping mapping;
  OwningOpRef<ModuleOp> module = produceStandaloneModule(
      symtab, exportedSymbols, mapping, overrideExported(compilationOptions));
  if (!module)
    return Error("failed to slice a standalone module for the target");
  // Override the target.
  eraseTargetInfo(*module);
  setTargetInfo(*module, target);

  // Tag the entry generator with a kernel ID so we can find the resulting
  // FuncOp after elaboration (which may rename symbols for offload targets).
  static constexpr uint64_t kAsmEntryKernelId = 0;
  if (!symbol.getParamValues().empty()) {
    GeneratorOp wrapper =
        generateInstantiateStub(func, symbol, name, mapping,
                                /*symtab=*/nullptr, kAsmEntryKernelId);
    setOffloadLaunchLoc(wrapper, launchLoc);
  } else {
    GeneratorOp sliced = cast<GeneratorOp>(mapping.lookup(func));
    ImplicitLocOpBuilder b(func.getLoc(), OpBuilder(sliced));
    SmallVector<Attribute> fnAttrs =
        llvm::to_vector(sliced.getFnAttrsAttr().getValue());
    fnAttrs.push_back(
        StringAttr::get(sliced->getContext(), "kgen.offload.kernelid"));
    fnAttrs.push_back(b.getIndexAttr(kAsmEntryKernelId));
    sliced.setFnAttrsAttr(ArrayAttr::get(sliced.getContext(), fnAttrs));
    setOffloadLaunchLoc(sliced, launchLoc);
  }

  // Lets a target annotate its own entry arguments before elaboration.
  if (backend) {
    if (auto entry = dyn_cast_or_null<GeneratorOp>(
            mlir::SymbolTable::lookupSymbolIn(*module, name)))
      backend->preprocessGenerator(entry, func, symbol, *module);
  }

  // Run elaboration through to the end of the optimization pipeline.
  mlir::PassManager pm(target.getContext());
  // Ignore potential error that could happen when `mojo` tool is called, which
  // does not register pass manager options.
  (void)pmOptions.configurePassManager(pm);

  pm.addPass(createElaborateGenerators(target, elaboratorOptions,
                                       compilationOptions, compileElaboratorAsm,
                                       compileOffloads));
  ::buildPostElaborationPipeline(pm, target, compilationOptions);

  if (failed(pm.run(*module)))
    return Error("failed to run the pass manager");
  // Find the entry function by kernel ID (robust against offload name
  // sanitization).
  if (!findFuncByKernelId(*module, kAsmEntryKernelId))
    return Error("internal error: cannot find kernel by its ID");

  // Handle the emission options.
  ErrorOrSuccess parseResult = parseEmissionOptions(clEmissionOptions);
  if (parseResult.isError()) {
    return parseResult.takeError();
  }

  // Prepare a buffer to write string output to.
  SmallVector<char> buf;
  buf.reserve(256 * 128); // 32 KB
  llvm::raw_svector_ostream os(buf);

  // When the backend owns the offload path, it runs its own MLIR lowering
  // pipeline and external toolchain to produce the device artifact; the
  // LLVM-based emission kinds below do not apply.
  if (backendOwnsOffload) {
    OffloadEmitContext emitCtx{compilationOptions, func.getLoc(), emissionKind,
                               &pmOptions, compiler->getTransformCache()};
    ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> artifactOr =
        backend->lowerAndEmitOffload(*module, emitCtx);
    if (artifactOr.isError())
      return artifactOr.takeError();
    os << artifactOr.takeValue()->getBuffer();
    return StringAttr::get(buf, StringType::get(func.getContext()));
  }

  // Emit the module in the requested form.
  switch (emissionKind) {
  case EmitAs::ASM:
    if (ErrorOrSuccess err = compiler->emitAssembly(std::move(module), os))
      return err.takeError();
    break;

  case EmitAs::LLVM:
  case EmitAs::LLVM_BITCODE: {
    LLVMModuleAndContext llvmModule;
    if (auto err = llvmModule.create([&](llvm::LLVMContext &ctx) {
          return compiler->lowerAllFuncsToLLVM(ctx, *module);
        }))
      return err.takeError();
    if (emissionKind == EmitAs::LLVM_BITCODE) {
      if (ErrorOrSuccess err = compiler->emitBitcode(*llvmModule, os))
        return err.takeError();
    } else {
      llvmModule->print(os, nullptr);
    }
    break;
  }

  case EmitAs::LLVM_OPT:
  case EmitAs::LLVM_OPT_BITCODE: {
    LLVMModuleAndContext llvmModule;
    if (ErrorOrSuccess err =
            compiler->lowerAllFuncsToLLVMAndOptimize(*module, llvmModule))
      return err.takeError();
    if (emissionKind == EmitAs::LLVM_OPT_BITCODE) {
      if (ErrorOrSuccess err = compiler->emitBitcode(*llvmModule, os))
        return err.takeError();
    } else {
      llvmModule->print(os, nullptr);
    }
  } break;

  case EmitAs::OBJECT:
    if (ErrorOrSuccess err = compiler->emitSharedObject(std::move(module), os))
      return err.takeError();
    break;
  }

  return StringAttr::get(buf, StringType::get(func.getContext()));
}

/// Cross-device closure compilation (the comptime `compile_closure` path).
static ErrorOr<CrossDeviceFunction>
compileElaboratorAsm(GeneratorOp func, FuncSymbolAttr symbol, StringAttr name,
                     const SymbolTable &symtab, TargetInfoAttr target,
                     EmitAs emissionKind, EmissionOptions emissionOptions,
                     CompilationOptions compilationOptions,
                     ElaborateGeneratorsOptions elaboratorOptions) {
  ErrorOr<StringAttr> compiledOr = compileStandaloneKernel(
      func, symbol, name, symtab, target, emissionKind, emissionOptions,
      compilationOptions, elaboratorOptions);
  if (compiledOr.isError())
    return compiledOr.takeError();
  return CrossDeviceFunction{compiledOr.takeValue()};
}

/// Per-kernel offload compilation.
static ErrorOr<OffloadCompilationResult> compileElaboratorKernel(
    GeneratorOp func, FuncSymbolAttr symbol, StringAttr name,
    LocationAttr launchLoc, const SymbolTable &symtab, TargetInfoAttr target,
    ArrayRef<EmitAs> emissionKinds, EmissionOptions emissionOptions,
    CompilationOptions compilationOptions,
    ElaborateGeneratorsOptions elaboratorOptions,
    llvm::StringMap<int> &nameCountMap,
    SmallVectorImpl<NamedAttribute> &pendingWrites) {
  assert(!emissionKinds.empty() && "expected at least one emission kind");
  // The kind `--emit` writes need not be one the kernel embeds.
  bool wantsOutputFile = !compilationOptions.offloadOutputPrefix.empty();
  EmitAs outputKind = compilationOptions.offloadOutputKind;
  SmallVector<EmitAs> kinds(emissionKinds.begin(), emissionKinds.end());
  if (wantsOutputFile && !llvm::is_contained(kinds, outputKind))
    kinds.push_back(outputKind);

  // An owning backend's artifact differs by kind, so every kind is compiled.
  DenseMap<EmitAs, StringAttr> contents;
  DenseMap<EmitAs, StringAttr> moduleNames;
  for (EmitAs kind : kinds) {
    ErrorOr<StringAttr> compiledOr = compileStandaloneKernel(
        func, symbol, name, symtab, target, kind, emissionOptions,
        compilationOptions, elaboratorOptions, launchLoc);
    if (compiledOr.isError())
      return compiledOr.takeError();
    StringAttr compiled = compiledOr.takeValue();
    contents.insert({kind, compiled});
    moduleNames.insert({kind, getXXH3Hash(compiled)});
  }

  if (wantsOutputFile) {
    StringAttr outputContent = contents.lookup(outputKind);
    assert(outputContent && "the output kind is compiled above");
    if (ErrorOrSuccess err = queueOffloadWrite(target, outputKind, name,
                                               outputContent.getValue(),
                                               nameCountMap, pendingWrites))
      return err.takeError();
  }

  return OffloadCompilationResult{std::move(contents), std::move(moduleNames)};
}

//===----------------------------------------------------------------------===//
// compileOffloads
//===----------------------------------------------------------------------===//

static ElaboratorCompileOffloadRetType compileOffloads(
    ModuleOp theModule,
    llvm::MapVector<TargetInfoAttr, OffloadInfo> &targetOffloadInfos,
    const SymbolTable &symtab, CompilationOptions compilationOptions,
    ElaborateGeneratorsOptions elabOptions) {

  DenseMap<
      TargetInfoAttr,
      llvm::DenseMap<std::string, DenseMap<uint64_t, OffloadCompilationResult>>>
      result;

  // Extract the initial bitcode library data from the original module.
  SmallVector<std::pair<bool, Attribute>> currentBitcodeLibs;
  if (auto bitcodeLibArrayAttr =
          theModule->getAttrOfType<LLVMBitcodeLibArrayAttr>(
              LLVMBitcodeLibArrayAttr::getBitcodeLibsAttrName()))
    bitcodeLibArrayAttr.externalize(currentBitcodeLibs);

  // Tracks how many times each sanitized kernel name has been used per
  // extension, to avoid collisions across targets. Keyed by "<name><ext>".
  llvm::StringMap<int> kernelNameCounts;

  // Pending offload writes: {fileName, content} pairs collected during
  // compilation and flushed to disk by flushOffloadWrites() after
  // cachedTransform.
  SmallVector<NamedAttribute> offloadPendingWrites;

  // The host `-fp-mode`, re-applied per group before any `contract=fast|off`
  // item from that offload's `emission_option` overrides it.
  const FpMode hostFpMode = compilationOptions.fpMode;

  // Compiling offload for different targets.
  // This loop cannot be parallelized since different targets may need
  // different llvm options that are global states.
  for (auto [target, info] : targetOffloadInfos) {
    llvm::DenseMap<std::string, DenseMap<uint64_t, OffloadCompilationResult>>
        &targetEmissionResult = result[target];

    for (auto [groupKey, offloadInfo] : info.groups) {

      DenseMap<uint64_t, OffloadCompilationResult> &targetResult =
          targetEmissionResult[groupKey];

      IRMapping mapping;

      // Configure the compilation options given the new target.
      compilationOptions.targetTriple = target.getTripleStr();
      compilationOptions.targetCpu = target.getArch();
      compilationOptions.targetFeatures = target.getFeatures();
      compilationOptions.targetAbi = target.getAbi();
      if (compilationOptions.targetAccelerator.empty()) {
#if MLRT_ACCELERATOR_SUPPORT
        compilationOptions.targetAccelerator =
            Driver::Device::getAcceleratorArchOrEmpty();
#endif
      }
      compilationOptions.relocModel = target.getRelocationModel();
      StringRef targetDataLayout = target.getDataLayout().toString();
      if (!targetDataLayout.empty())
        compilationOptions.targetDataLayout = targetDataLayout;
      // Every offload compile below -- bundled or per-kernel -- needs the same
      // options derived from this group.
      if (ErrorOrSuccess applied = applyOffloadEmissionOptions(
              offloadInfo.emissionOptions, offloadInfo.emissionLinkOptions,
              hostFpMode, compilationOptions);
          applied.isError())
        return applied.takeError();
      offloadInfo.emissionOptions = compilationOptions.emissionOptions;

      // A backend that owns offload lowering emits one artifact per entry
      // function, so there is nothing to bundle: slice and compile each kernel
      // on its own. A target whose emitter accepts one entry function per
      // artifact asks for the same treatment. This sits after the option setup
      // above so the per-kernel compiles see the same fp-mode, target-abi and
      // link options as a bundled group would. Each compile below parses its
      // options into LLVM's registered cl options, so they are reset after the
      // loop.
      ErrorOr<const TargetBackend *> offloadBackendOr =
          TargetBackendRegistry::get().lookup(target.getTriple());
      const TargetBackend *offloadBackend =
          offloadBackendOr.isError() ? nullptr : *offloadBackendOr;
      const TargetTraits *traits =
          offloadBackend ? offloadBackend->traits() : nullptr;
      bool perKernel =
          (traits && traits->requiresPerKernelOffload()) ||
          (offloadBackend && offloadBackend->ownsOffloadLowering());
      if (perKernel) {
        SmallVector<StringRef> perKernelOptions;
        StringRef(offloadInfo.emissionOptions)
            .split(perKernelOptions, /*Separator=*/",",
                   /*MaxSplit=*/-1, /*KeepEmpty=*/false);

        TargetInfoAttr kernelTarget =
            offloadInfo.slicedTarget ? offloadInfo.slicedTarget : target;
        for (auto &[op, symbols] : offloadInfo.symbols) {
          auto func = cast<GeneratorOp>(op);
          for (auto &[symbol, kernelInfo] : symbols) {
            assert(!kernelInfo.emissionKinds.empty() &&
                   "bundleCompileOffloadOp inserts at least one EmitAs");
            SmallVector<EmitAs> emissionKinds(kernelInfo.emissionKinds.begin(),
                                              kernelInfo.emissionKinds.end());
            ErrorOr<OffloadCompilationResult> kernelOr =
                compileElaboratorKernel(
                    func, symbol, kernelInfo.name, kernelInfo.launchLoc, symtab,
                    kernelTarget, emissionKinds, perKernelOptions,
                    compilationOptions, elabOptions, kernelNameCounts,
                    offloadPendingWrites);
            if (kernelOr.isError())
              return kernelOr.takeError();
            targetResult.insert({kernelInfo.kernelId, kernelOr.takeValue()});
          }
        }

        // `compileStandaloneKernel` parses these into LLVM's registered cl
        // options per kernel and does not reset them, so restore this loop's
        // per-target invariant here instead of leaking one target's
        // configuration into the next. The intercepted options are excluded
        // because that path deliberately never parses them as cl options.
        SmallVector<StringRef> clPerKernelOptions;
        llvm::copy_if(
            perKernelOptions, std::back_inserter(clPerKernelOptions),
            [](StringRef item) { return !isInterceptedEmissionOption(item); });
        if (ErrorOrSuccess resetOr = resetEmissionOptions(clPerKernelOptions);
            resetOr.isError())
          return resetOr.takeError();

        continue;
      }

      OwningOpRef<ModuleOp> module =
          produceStandaloneModule(symtab, offloadInfo.exportedSymbols, mapping,
                                  overrideExported(target.getTriple()));
      if (!module) {
        return Error("failed to slice a standalone module for offload "
                     "compilation");
      }

      // Override the target.
      eraseTargetInfo(*module);
      setTargetInfo(*module, offloadInfo.slicedTarget ? offloadInfo.slicedTarget
                                                      : target);
      SymbolTable slicedSymtab(*module);

      // Collect the callee names once per group, so the callee check below is
      // a set lookup instead of a walk of the whole module for every kernel.
      DenseSet<FlatSymbolRefAttr> callees;
      module->walk(
          [&](CallOp call) { callees.insert(call.getCalleeSymbol()); });

      // Collect FuncSymbolAttr names to rename.
      DenseMap<SymbolRefAttr, StringAttr> symToRename;

      for (auto [op, symbolInfo] : offloadInfo.symbols) {
        // If there are input parameters, we have to go generate a stub to root
        // instantiation of the generator. Go find the cloned generator.
        auto func = cast<GeneratorOp>(op);

        // Stamp the group's launch metadata on the clone, never on `func`: the
        // source generator is shared by every group that offloads it, and all
        // bundling completes before any slicing, so writing it there would let
        // the last group win for all of them.
        if (offloadInfo.targetAttrs) {
          StringRef attrName =
              CompileOffloadOp::getTargetAttrsForwardedAttrName();
          Operation *sliced = mapping.lookup(func);
          sliced->setAttr(attrName, offloadInfo.targetAttrs);
          KGEN_DEBUG(0, {
            llvm::dbgs() << "Offload kernel " << func.getSymName()
                         << " target_attrs: "
                         << sliced->getDiscardableAttr(attrName) << "\n";
          });
        }

        StringAttr newCalleeName = StringAttr::get(
            func->getContext(),
            FlatSymbolRefAttr::get(func).getAttr().str() + "_callee");

        std::optional<StringAttr> newName;
        for (auto [symbol, kernelInfo] : symbolInfo) {
          if (!symbol.getParamValues().empty()) {
            // Add "_callee" postfix to the generator that is both a callee of a
            // kernel and a kernel entry function itself. So that we don't end
            // up with two functions with the same name one for the kernel entry
            // wrapper for instantiated stub, and one for the callee in another
            // kernel (they have different function bodies).
            auto funcSym = FlatSymbolRefAttr::get(func);
            if (callees.contains(funcSym)) {
              newName = newCalleeName;
              symToRename.insert({funcSym, newCalleeName});
            }

            GeneratorOp wrapper =
                generateInstantiateStub(func, symbol, kernelInfo.name, mapping,
                                        &slicedSymtab, kernelInfo.kernelId);
            setOffloadLaunchLoc(wrapper, kernelInfo.launchLoc);
          } else {
            // Set kernelId
            GeneratorOp sliced = cast<GeneratorOp>(mapping.lookup(func));
            ImplicitLocOpBuilder b(func.getLoc(), OpBuilder(sliced));
            SmallVector<Attribute> fnAttrs =
                llvm::to_vector(sliced.getFnAttrsAttr().getValue());
            fnAttrs.push_back(
                StringAttr::get(sliced->getContext(), "kgen.offload.kernelid"));
            fnAttrs.push_back(b.getIndexAttr(kernelInfo.kernelId));
            sliced.setFnAttrsAttr(ArrayAttr::get(sliced.getContext(), fnAttrs));
            setOffloadLaunchLoc(sliced, kernelInfo.launchLoc);
          }
        }
        if (newName) {
          // Rename the generator since it is used both as kernel entry function
          // and callee for another kernel.
          GeneratorOp sliced = cast<GeneratorOp>(mapping.lookup(func));
          sliced.setSymNameAttr(*newName);
        }
      }

      // Replace the FuncSymbolAttr names for the renamed generator references.
      if (!symToRename.empty()) {
        mlir::AttrTypeReplacer replacer;
        replacer.addReplacement([&](FuncSymbolAttr attr) {
          auto iter = symToRename.find(attr.getSymbol());
          if (iter != symToRename.end())
            return FuncSymbolAttr::get(iter->second, attr.getType(),
                                       attr.getParamValues());
          return attr;
        });

        replacer.recursivelyReplaceElementsIn(*module, /*replaceAttrs=*/true,
                                              /*replaceLocs=*/true,
                                              /*replaceTypes=*/true);
      }

      // Initialize the object compiler.
      PassManagerConfigOptions pmOptions;
      pmOptions.applyPassManagerCLOptions = true; // enable print options
      ErrorOr<std::unique_ptr<ObjectCompiler>> compilerOr =
          ObjectCompiler::create(kMojoCacheBaseDirName,
                                 compilationOptions, /*isJIT=*/
                                 false, *target.getContext(), pmOptions);

      if (compilerOr.isError())
        return compilerOr.takeError();

      std::unique_ptr<ObjectCompiler> compiler = compilerOr.takeValue();

      // Set the current bitcode libraries on the ObjectCompiler.
      if (!currentBitcodeLibs.empty())
        compiler->getBitcodeLibs() = currentBitcodeLibs;

      // Backends owning offload lowering left through the per-kernel branch
      // above, so everything reaching here needs an LLVM TargetMachine.
      ErrorOr<std::unique_ptr<llvm::TargetMachine>> tmOr =
          createTargetMachine(compilationOptions, /*isJIT=*/false);
      if (tmOr.isError())
        return tmOr.takeError();
      std::unique_ptr<llvm::TargetMachine> tm = tmOr.takeValue();

      // Run elaboration through to the end of the optimization pipeline.
      // The scope comes before the pass manager in this declaration. Thus
      // the program destroys the pass manager first. Then the pass manager
      // reports into a scope that is still active.
      mlir::TimingScope offloadTiming =
          nestMLIROffloadScope(compilationOptions);

      mlir::PassManager pm(target.getContext());
      // Ignore potential error that could happen when `mojo` tool is called,
      // which does not register pass manager options.
      (void)pmOptions.configurePassManager(pm);
      // `configurePassManager` stops at that error. It stops before it reads
      // the timing scope. Thus this code starts the timing. A command
      // without the option gives an empty scope. An empty scope adds no times
      // to the pass manager.
      pm.enableTiming(offloadTiming);

      pm.addPass(
          createElaborateGenerators(target, elabOptions, compilationOptions,
                                    compileElaboratorAsm, compileOffloads));

      ::buildPostElaborationPipeline(pm, target, compilationOptions);

      if (failed(pm.run(*module)))
        return Error("failed to run the pass manager for offload functions");

      // Output file basename for each kernel, keyed by kernel ID.
      llvm::MapVector<uint64_t, mlir::StringAttr> kernelFileNames;

      llvm::DenseMap<uint64_t, llvm::SmallSet<EmitAs, 4>> kernelEmissionKinds;

      for (auto [op, symbols] : offloadInfo.symbols) {
        for (auto [symbol, kernel] : symbols) {
          FuncOp kernelFunc = findFuncByKernelId(*module, kernel.kernelId);
          if (!kernelFunc)
            return Error("internal error: cannot find kernel by its ID");

          // renameFunctions has already run, so sym_name is the exact name
          // that will be emitted. Use it directly as the output file basename
          // so the file name always matches the symbol inside.
          mlir::StringAttr nameForFile = kernelFunc.getSymNameAttr();
          assert(nameForFile && !nameForFile.getValue().empty() &&
                 "kernel sym_name must be non-empty after renameFunctions");
          kernelFileNames.insert({kernel.kernelId, nameForFile});
          kernelEmissionKinds.insert({kernel.kernelId, kernel.emissionKinds});
        }
      }

      // If saving offload kernel output files, request the appropriate emission
      // kind (ASM or LLVM IR) for all kernels.
      if (!compilationOptions.offloadOutputPrefix.empty()) {
        ErrorOr<const TargetTraits *> traitsOr =
            TargetTraitsRegistry::get().lookup(target.getTriple());
        const TargetTraits *traits = traitsOr.isError() ? nullptr : *traitsOr;
        // Targets that don't emit a standalone offload object skip OBJECT; the
        // emitted file is aliased under the OBJECT key below so
        // rewriteCompileOffloadOp still finds a value to embed.
        bool aliasFileAsObject = traits && !traits->emitsOffloadObjectFile();
        for (auto &[id, kinds] : kernelEmissionKinds) {
          kinds.insert(compilationOptions.offloadOutputKind);
          if (aliasFileAsObject)
            kinds.erase(EmitAs::OBJECT);
        }
      }

      // Handle the emission options.
      // These are the global llvm options needed to compile this target.
      // These options can't be kernel specific since they are global llvm
      // states, they are shared for parallel kernel compilation. However,
      // offloads for different targets won't have to share since we compile
      // them in order and we can reset these options for each targets.
      SmallVector<StringRef> emissionOptions;
      StringRef(offloadInfo.emissionOptions)
          .split(emissionOptions, /*Separator=*/",",
                 /*MaxSplit=*/-1, /*KeepEmpty=*/false);
      // `applyOffloadEmissionOptions` already set the intercepted options in
      // `compilationOptions`.
      llvm::erase_if(emissionOptions, isInterceptedEmissionOption);

      KGEN_DEBUG(0, {
        llvm::dbgs() << "Emit offloads with options: "
                     << offloadInfo.emissionOptions << "\n";
      });
      ErrorOrSuccess parseResult = parseEmissionOptions(emissionOptions);
      if (parseResult.isError()) {
        return parseResult.takeError();
      }

      ErrorOr<DenseMap<uint64_t, DenseMap<EmitAs, BufferRef>>>
          compiledKernelsOr = compiler->emitOffloadKernels(std::move(module),
                                                           kernelEmissionKinds);

      if (compiledKernelsOr.isError())
        return compiledKernelsOr.takeError();

      // Extract the updated bitcode libraries from ObjectCompiler for the
      // next iteration.
      if (!compiler->getBitcodeLibs().empty())
        currentBitcodeLibs = compiler->getBitcodeLibs();

      for (auto idAndKernels : *compiledKernelsOr) {
        uint64_t kernelID = idAndKernels.first;
        DenseMap<EmitAs, BufferRef> &bufs = idAndKernels.second;

        auto iter = kernelFileNames.find(kernelID);
        if (iter == kernelFileNames.end())
          return Error("Can't find offload kernel.");

        DenseMap<EmitAs, StringAttr> contents;
        DenseMap<EmitAs, StringAttr> moduleNames;

        for (auto kindAndContent : bufs) {
          EmitAs kind = kindAndContent.first;
          // Defer this offload output write: encode it on the module so it
          // survives cachedTransform serialization and flushOffloadWrites()
          // can flush it to disk after cachedTransform returns, on both
          // cache-hit and cache-miss paths.
          if (!compilationOptions.offloadOutputPrefix.empty() &&
              kind == compilationOptions.offloadOutputKind) {
            if (ErrorOrSuccess err =
                    queueOffloadWrite(target, kind, iter->second,
                                      kindAndContent.second->getBuffer(),
                                      kernelNameCounts, offloadPendingWrites))
              return err.takeError();
          }
          StringAttr content =
              StringAttr::get(kindAndContent.second->getBuffer(),
                              StringType::get(theModule->getContext()));
          contents.insert({kind, content});
          moduleNames.insert({kind, getXXH3Hash(content)});
        }

        // Targets that don't emit a standalone offload object didn't compile
        // OBJECT; alias the emitted file (ASM or LLVM IR) under the OBJECT key
        // so rewriteCompileOffloadOp, which always looks up contents[OBJECT],
        // still finds a value to embed in the host module.
        ErrorOr<const TargetTraits *> traitsOr =
            TargetTraitsRegistry::get().lookup(target.getTriple());
        const TargetTraits *traits = traitsOr.isError() ? nullptr : *traitsOr;
        if (!compilationOptions.offloadOutputPrefix.empty() && traits &&
            !traits->emitsOffloadObjectFile()) {
          EmitAs fileKind = compilationOptions.offloadOutputKind;
          auto fileIt = contents.find(fileKind);
          if (fileIt != contents.end() && !contents.count(EmitAs::OBJECT)) {
            contents.insert({EmitAs::OBJECT, fileIt->second});
            moduleNames.insert({EmitAs::OBJECT, moduleNames[fileKind]});
          }
        }

        targetResult.insert(
            {kernelID, OffloadCompilationResult{std::move(contents),
                                                std::move(moduleNames)}});
      }

      // Reset the global llvm options once compiling this target is done.
      ErrorOrSuccess resetResult = resetEmissionOptions(emissionOptions);
      if (resetResult.isError()) {
        return resetResult.takeError();
      }
    }
  }

  // Encode pending offload writes as a module attribute so cachedTransform
  // serializes them; flushOffloadWrites() drains them after.
  if (!offloadPendingWrites.empty()) {
    theModule->setAttr(
        kOffloadWritesAttrName,
        DictionaryAttr::get(theModule->getContext(), offloadPendingWrites));
  }

  // Set the final updated bitcode library data back on the original module.
  if (!currentBitcodeLibs.empty()) {
    SmallVector<LLVMBitcodeLibAttr> finalLibAttrs;
    for (const auto &[used, library] : currentBitcodeLibs)
      finalLibAttrs.push_back(LLVMBitcodeLibAttr::get(used, library));

    LLVMBitcodeLibArrayAttr finalArrayAttr =
        LLVMBitcodeLibArrayAttr::get(theModule->getContext(), finalLibAttrs);
    theModule->setAttr(LLVMBitcodeLibArrayAttr::getBitcodeLibsAttrName(),
                       finalArrayAttr);
  }

  return result;
}

//===----------------------------------------------------------------------===//
// Caching
//===----------------------------------------------------------------------===//

/// Returns Mojo transform backend, or an error if the backend could not be
/// created.
static ErrorOr<RCRef<Cache::BlobCacheBackend>>
getMojoCacheBackend(const CompilationOptions &options) {
  std::filesystem::path path(kMojoCacheBaseDirName.str());
  if (!options.cacheBaseExtra.empty())
    path = path / options.cacheBaseExtra;
  path = path / "transform";
  // Interpreter libraries act as part of the compiler, so each set of them gets
  // its own cache, as getBinaryID() does for a CUDA toolchain path. The key is
  // each library's file name and contents. The compiler does not see what a
  // library depends on, so by convention its author puts a version in the
  // name, such as libmoka_compiler.v1.1.so, and bumps it when a dependency
  // changes.
  std::string version = getVersionString();
  if (!options.interpreterLibs.empty()) {
    std::string key;
    for (const std::string &lib : options.interpreterLibs) {
      llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> bytes =
          llvm::MemoryBuffer::getFile(lib, /*IsText=*/false,
                                      /*RequiresNullTerminator=*/false);
      if (!bytes) {
        return Error(Twine("cannot read interpreter library '") + lib +
                     "': " + bytes.getError().message());
      }
      key += std::filesystem::path(lib).filename().string() + ":" +
             llvm::utohexstr(XXH3_64bits((*bytes)->getBufferStart(),
                                         (*bytes)->getBufferSize())) +
             "\n";
    }
    version += "-" + llvm::utohexstr(XXH3_64bits(key.data(), key.size()));
  }
  return Cache::getLocalDefaultBackendChain(
      path, version,
      Cache::CacheOwner{getVersionBinaryPath(), getVersionBuildID()});
}

//===----------------------------------------------------------------------===//
// createElaborateGeneratorsWithDefaultJIT
//===----------------------------------------------------------------------===//

/// Create an instance of the elaborator pass using the given configuration.
/// The created elaborator pass uses a default specialization executor that
/// JITs and executes in-process.
std::unique_ptr<Pass> KGEN::createElaborateGeneratorsWithDefaultJIT() {
  return createElaborateGenerators(TargetInfoAttr(), /*elabOpts=*/{},
                                   /*options=*/{}, compileElaboratorAsm,
                                   compileOffloads);
}

std::unique_ptr<Pass> KGEN::createElaborateGeneratorsWithDefaultJIT(
    const std::string &cacheBaseExtra) {
  CompilationOptions options;
  options.cacheBaseExtra = cacheBaseExtra;
  return createElaborateGenerators(TargetInfoAttr(), /*elabOpts=*/{}, options,
                                   compileElaboratorAsm, compileOffloads);
}

//===----------------------------------------------------------------------===//
// populateElaborateModulePasses
//===----------------------------------------------------------------------===//

void KGEN::populateElaborateModulePasses(mlir::PassManager &pm,
                                         TargetInfoAttr target,
                                         const CompilationOptions &options) {
  buildElaborateModulePipeline(pm, target, options, compileElaboratorAsm,
                               compileOffloads);
  ::buildPostElaborationPipeline(pm, target, options);
}

//===----------------------------------------------------------------------===//
// Default JIT Configuration
//===----------------------------------------------------------------------===//

ErrorOr<std::unique_ptr<ExecutionEngine>> KGEN::initializeExecutionEngine(
    MLIRContext &context, const CompilationOptions &compilationOptions,
    ExecutionEngineOptions executionEngineOptions, bool isJIT,
    PassManagerConfigOptions pmOptions) {

  // Now create the execution engine so we can JIT.
  auto tmOr = createTargetMachine(compilationOptions, isJIT);
  if (tmOr.isError())
    return tmOr.takeError();

  return ExecutionEngine::createWithStandardLayers(
      std::move(executionEngineOptions), **tmOr);
}

//===----------------------------------------------------------------------===//
// KGENCompiler
//===----------------------------------------------------------------------===//

KGENCompiler::KGENCompiler(MLIRContext &context, CompilationOptions options,
                           PassManagerConfigOptions pmConfigOptions)
    : options(std::move(options)), pmConfigOptions(std::move(pmConfigOptions)),
      context(context) {
  // Every pass that builds a parameter use-def graph reads this.
  context.getOrLoadDialect<KGENDialect>()->setRunParameterVerifier(
      this->options.runParameterVerifier);
}

ErrorOrSuccess KGENCompiler::runKGENPipeline(ModuleOp theModule,
                                             TargetInfoAttr target) {
  auto cacheBackend = getMojoCacheBackend(options);
  if (cacheBackend.isError())
    return cacheBackend.takeError();

  // Run the passes as a cached transform.
  ContextRef ctx = loadContext(target.getContext());

  auto transformCache =
      RCRef<Cache::TransformCache>::create(std::move(*cacheBackend));

  return runKGENPipeline(
      theModule, target, transformCache,
      ctx->get<AsyncRT::CPUDevice>()->getReadyChain().copy());
}

static mlir::PassManager
createPassManager(const std::optional<std::string> &operationName,
                  MLIRContext *context) {
  if (operationName)
    return {context, *operationName};
  return {context};
}

/// Name of the module attribute recording which offload output files were
/// requested using the `--emit` flag on mojo build. Only the kind is recorded,
/// not the output prefix.
static constexpr llvm::StringLiteral kOffloadRequestAttrName =
    "kgen.offload_output_request";

ErrorOrSuccess
KGENCompiler::runKGENPipeline(ModuleOp theModule, TargetInfoAttr target,
                              RCRef<Cache::TransformCache> transformCache,
                              AnyAsyncValueRef chain) {
  // Set the target now, so it's included in the cache key.
  if (!getTargetInfo(theModule))
    setTargetInfo(theModule, target);

  // Elaboration only records the offload files when the build asked for them.
  // Put the request in the cache key too, so an `--emit asm` build does not
  // reuse an entry from a build that skipped the files.
  if (!options.offloadOutputPrefix.empty())
    theModule->setAttr(
        kOffloadRequestAttrName,
        mlir::StringAttr::get(&context,
                              stringifyEmitAs(options.offloadOutputKind)));

  // Declared before `pm` so it outlives the pass manager reporting into it.
  mlir::TimingScope timing = pmConfigOptions.nestTimingScope("KGEN pipeline");
  mlir::PassManager pm =
      createPassManager(pmConfigOptions.operationName, &context);

  ErrorOrSuccess configPM = pmConfigOptions.configurePassManager(pm, timing);
  if (configPM)
    return configPM.takeError();

  // Populate the passes.
  buildGenerateLibraryPipeline(pm, options);
  populateElaborateModulePasses(pm, target, options);

  // Run the passes as a cached transform.
  AsyncRT::AnyAsyncValueRef ready = Cache::cachedTransform(
      theModule, transformCache.copy(), std::move(chain), pm);

  // This await here is important since pm is local in this function.
  AsyncRT::await(ready);
  if (ready.isError())
    return ready.takeDiagnostic().getMessage().copy();

  // Flush pending offload writes.  Runs after cachedTransform on both hit and
  // miss paths, so files are always produced.
  if (!options.offloadOutputPrefix.empty()) {
    if (auto err = flushOffloadWrites(theModule, options.offloadOutputPrefix))
      return err;
    // This attribute changes the elaborator behavior only.
    // The back-end does not use it, so remove the attribute
    // here, to avoid polluting the back end cache.
    theModule->removeAttr(kOffloadRequestAttrName);
  }

  return success();
}

ErrorOrSuccess KGENCompiler::runGenerateLibraryPipeline(ModuleOp module) {
  auto cacheBackend = getMojoCacheBackend(options);
  if (cacheBackend.isError())
    return cacheBackend.takeError();
  auto transformCache =
      RCRef<Cache::TransformCache>::create(std::move(*cacheBackend));

  mlir::PassManager pm =
      createPassManager(pmConfigOptions.operationName, &context);

  ErrorOrSuccess configPM = pmConfigOptions.configurePassManager(pm);
  if (configPM) {
    return Error(
        std::string("configure PassManager in "
                    "KGENCompiler::runGenerateLibraryPipeline failed, ") +
        configPM.getError());
  }

  buildGenerateLibraryPipeline(pm, options);

  AsyncRT::CPUDevice &cpuDevice =
      *loadContext(module.getContext())->get<AsyncRT::CPUDevice>();
  AsyncRT::AnyAsyncValueRef ready = Cache::cachedTransform(
      module, transformCache.copy(),
      AsyncValueRef<Chain>::createReady(cpuDevice), pm,
      [](mlir::Operation *) {}, [](mlir::Operation *) {});

  // This await here is important since pm is local in this function.
  AsyncRT::await(ready);
  if (ready.isError())
    return ready.takeDiagnostic().getMessage().copy();

  return success();
}

LogicalResult KGENCompiler::runCheckLITPipeline(ModuleOp module) {
  mlir::PassManager pm =
      createPassManager(pmConfigOptions.operationName, &context);

  ErrorOrSuccess configPM = pmConfigOptions.configurePassManager(pm);
  if (configPM) {
    return Error(std::string("configure PassManager in "
                             "KGENCompiler::runCheckLITPipeline failed, ") +
                 configPM.getError());
  }

  buildCheckLITPipeline(pm, options);
  return pm.run(module);
}

/// Run the compilation pipeline till the end of elaboration to produce a fully
/// concrete KGEN module. This allows the transform to be cached.
/// Note that this function also awaits the AsyncValue because it uses
/// a local PassManager.
/// Returns the same AnyAsyncValueRef for error handling in the caller
/// if needed.
ErrorOrSuccess KGENCompiler::runElaborationPipeline(
    ModuleOp module, TargetInfoAttr target, AsyncRT::CPUDevice &cpuDevice,
    std::optional<AnyAsyncValueRef> chain,
    std::function<void(Operation *)> moreOnMiss,
    std::function<void(Operation *)> moreOnHit) {

  // Set the target now, so it's included in the cache key.
  if (!getTargetInfo(module))
    setTargetInfo(module, target);

  mlir::PassManager pm =
      createPassManager(pmConfigOptions.operationName, &context);

  ErrorOrSuccess configPM = pmConfigOptions.configurePassManager(pm);
  if (configPM)
    return configPM.takeError();

  populateElaborateModulePasses(pm, target, options);
  auto cacheBackend = getMojoCacheBackend(options);

  if (cacheBackend.isError() || !chain) {
    if (failed(pm.run(module)))
      return Error("KGENCompiler::runElaborationPipeline failed");
    return success();
  }

  AnyAsyncValueRef ready = Cache::cachedTransform(
      module, RCRef<Cache::TransformCache>::create(std::move(*cacheBackend)),
      std::move(*chain), pm, std::move(moreOnMiss), std::move(moreOnHit));

  // This await here is important since pm is local in this function.
  AsyncRT::await(ready);
  if (ready.isError())
    return ready.takeDiagnostic().getMessage().copy();
  return success();
}

static ErrorOrSuccess
setEmissionOptions(llvm::DenseMap<llvm::StringRef, llvm::cl::Option *> &options,
                   StringRef emissionOpt, bool reset) {
  if (!emissionOpt.contains("=")) {
    return Error("emission option must be of the form `option=value`");
  }

  auto [key, value] = emissionOpt.split("=");
  // Bool spellings are lowercased since the bool parsers only accept
  // lowercase.
  bool isBoolSpelling =
      value.equals_insensitive("true") || value.equals_insensitive("false");
  std::string normalizedValue = isBoolSpelling ? value.lower() : value.str();

  llvm::cl::Option *opt = options.lookup(key);
  if (!opt) {
    // LLVM declares this option in TableGen, so its value lives in
    // `getEmissionLibraryOptions`, which only `parseCommandLineOptions` sets.
    llvm::cl::LibraryOptionsContext &libraryOptions =
        getEmissionLibraryOptions();
    if (reset) {
      // Parse the other set options again into an empty context.
      std::string prefix = ("-" + key + "=").str();
      SmallVector<std::string> keptArgs;
      for (const char *arg : libraryOptions.args())
        if (!StringRef(arg).starts_with(prefix))
          keptArgs.push_back(arg);
      SmallVector<const char *> argv = {"mojo"};
      for (const std::string &arg : keptArgs)
        argv.push_back(arg.c_str());
      llvm::cl::LibraryOptionsContext kept;
      if (!llvm::cl::parseCommandLineOptions(kept, argv, "", &llvm::nulls()))
        return Error("cannot reset emission option \"" + Twine(key) + "\"");
      libraryOptions.assign(kept);
      return success();
    }
    std::string arg = ("-" + key + "=" + normalizedValue).str();
    const char *argv[] = {"mojo", arg.c_str()};
    std::string parseErrors;
    llvm::raw_string_ostream errs(parseErrors);
    if (llvm::cl::parseCommandLineOptions(libraryOptions, argv, "", &errs))
      return success();
    if (StringRef(parseErrors).contains("Unknown command line argument"))
      return Error("emission option \"" + Twine(key) + "\" is not found");
    return Error("invalid value \"" + Twine(value) +
                 "\" for emission option \"" + key +
                 "\": " + StringRef(parseErrors).trim());
  }
  if (reset) {
    opt->reset();
    return success();
  }
  // `addOccurrence` dispatches to the option's own value parser, so any
  // registered option type (bool, int, enum, string) is supported.
  if (opt->addOccurrence(0, key, normalizedValue))
    return Error("invalid value \"" + Twine(value) +
                 "\" for emission option \"" + key + "\"");
  return success();
}

ErrorOrSuccess KGEN::parseEmissionOptions(EmissionOptions emissionOptions) {
  // Handle the emission options.
  // Parse the emission options from a comma separated list of values.
  llvm::DenseMap<llvm::StringRef, llvm::cl::Option *> &options =
      llvm::cl::getRegisteredOptions();

  for (StringRef elem : emissionOptions) {
    ErrorOrSuccess setOr = setEmissionOptions(options, elem, false);
    if (setOr.isError())
      return setOr.takeError();
  }
  return success();
}

ErrorOrSuccess KGEN::resetEmissionOptions(EmissionOptions emissionOptions) {
  // Handle the emission options.
  // Parse the emission options from a comma separated list of values.
  llvm::DenseMap<llvm::StringRef, llvm::cl::Option *> &options =
      llvm::cl::getRegisteredOptions();

  for (StringRef elem : emissionOptions) {
    ErrorOrSuccess setOr = setEmissionOptions(options, elem, true);
    if (setOr.isError())
      return setOr.takeError();
  }
  return success();
}
