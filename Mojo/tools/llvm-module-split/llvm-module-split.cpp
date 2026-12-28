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

#include "AsyncRT/Runtime/HostSystem.h"
#include "Config/Version.h"
#include "Mojo/Compiler/LLVMIRUtils.h"
#include "Mojo/Compiler/ObjectCompiler.h"
#include "Mojo/Compiler/Target/TargetBackend.h"
#include "Mojo/ExecutionEngine/ExecutionEngine.h"
#include "Mojo/Support/CompilerProfiling.h"
#include "Mojo/ToolCommon/CLOptions.h"
#include "Mojo/ToolCommon/InitAllDialects.h"
#include "Mojo/TransformUtils/SlicingUtils.h"
#include "Support/CommonCLOptions.h"
#include "Support/MDialect/MDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"
#include <memory>
#include <string>
#include <utility>

using namespace M;
using namespace KGEN;
using namespace mlir;
using namespace llvm;

//===----------------------------------------------------------------------===//
// Module Splitter
//===----------------------------------------------------------------------===//

namespace {
class CLOptions : public CLOptionsBase {

public:
  CLOptions(int argc, char **argv, bool skipInitLLVM = false)
      : CLOptionsBase(argc, argv, options, skipInitLLVM) {}

  OptionsBase options;
  std::string inputFilename{"-"};
  std::string outputPrefix{"-"};
  bool perFunctionSplit = false;
  bool outlineSharedSubtrees = false;
  std::string passes;
  bool dedupSharedFunctions = false;
  bool timeTrace = false;
  int timeTraceGranularity = 0;

private:
  llvm::cl::OptionCategory cat{"Common command line options"};

  M::cl::MOpt<std::string, true> inputFilenameOpt{
      llvm::cl::Positional,
      llvm::cl::desc("<input file: .mlir in the LLVM dialect, else LLVM IR>"),
      llvm::cl::location(inputFilename), llvm::cl::cat(cat)};

  M::cl::MOpt<std::string, true> outputPrefixOpt{
      "output-prefix", llvm::cl::desc("output prefix"),
      llvm::cl::value_desc("output prefix"), llvm::cl::location(outputPrefix),
      llvm::cl::cat(cat)};

  M::cl::MOpt<bool, true> perFunctionSplitOpt{
      "per-func", llvm::cl::desc("split each function into separate modules"),
      llvm::cl::value_desc("split each function into separate modules"),
      llvm::cl::location(perFunctionSplit), llvm::cl::cat(cat)};

  M::cl::MOpt<bool, true> outlineSharedSubtreesOpt{
      "outline-shared-subtrees",
      llvm::cl::desc("emit a subtree reached from many anchors into a module "
                     "of its own instead of cloning it into each"),
      llvm::cl::location(outlineSharedSubtrees), llvm::cl::cat(cat)};

  M::cl::MOpt<std::string, true> passesOpt{
      "passes",
      llvm::cl::desc("run this pipeline, in the syntax of `opt -passes`, on "
                     "each module of the split"),
      llvm::cl::location(passes), llvm::cl::cat(cat)};

  M::cl::MOpt<bool, true> dedupSharedFunctionsOpt{
      "dedup-shared-functions",
      llvm::cl::desc("as ObjectCompiler does, split each module per function "
                     "after --passes, and emit a function that several modules "
                     "define only from the highest one that defines it"),
      llvm::cl::location(dedupSharedFunctions), llvm::cl::cat(cat)};

  M::cl::MOpt<bool, true> timeTraceOpt{
      "time-trace",
      llvm::cl::desc("Turn on time profiler. Generates JSON file "
                     "called kgen.trace.json in the derived directory."),
      llvm::cl::location(timeTrace), llvm::cl::cat(cat)};

  M::cl::MOpt<int, true> timeTraceGranularityOpt{
      "time-trace-granularity",
      llvm::cl::desc("Minimum time granularity (in microseconds) "
                     "traced by time profiler."),
      llvm::cl::location(timeTraceGranularity), llvm::cl::cat(cat)};
};

} // namespace

/// Reads a module from a file.  On error, messages are written to stderr
/// and null is returned.
static std::unique_ptr<Module> readModule(LLVMContext &Context,
                                          StringRef Name) {
  SMDiagnostic diag;
  std::unique_ptr<Module> m = parseIRFile(Name, diag, Context);
  if (!m)
    diag.print("llvm-module-split", errs());
  return m;
}

using SliceOutputFn =
    llvm::function_ref<void(llvm::unique_function<LLVMModuleAndContext()>,
                            std::optional<int64_t>, unsigned)>;

using SharedFunctions = llvm::StringMap<llvm::SmallVector<unsigned>>;

/// Splits a module in the LLVM dialect as `ObjectCompiler` does before
/// translation, then translates each slice to LLVM IR. `sharedFns` gets
/// `LLVMDialectModuleSplitter::getSharedFunctions`.
static LogicalResult splitLLVMDialect(StringRef inputFilename,
                                      bool outlineSharedSubtrees,
                                      SliceOutputFn output,
                                      SharedFunctions &sharedFns) {
  DialectRegistry registry;
  registry.insert<MDialect>();
  registerKGENToLLVMTranslation(registry);
  MLIRContext context(registry);
  llvm::SourceMgr sourceMgr;
  SourceMgrDiagnosticHandler diagHandler(sourceMgr, &context);
  OwningOpRef<ModuleOp> module =
      parseSourceFile<ModuleOp>(inputFilename, sourceMgr, &context);
  if (!module || failed(mlir::verify(*module)))
    return mlir::failure();

  // A target that is not registered has no shared memory.
  const TargetBackend *backend = nullptr;
  if (auto triple = (*module)->getAttrOfType<StringAttr>(
          mlir::LLVM::LLVMDialect::getTargetTripleAttrName())) {
    M::ErrorOr<const TargetBackend *> backendOr =
        TargetBackendRegistry::get().lookup(llvm::Triple(triple.getValue()));
    if (!backendOr.isError())
      backend = *backendOr;
  }
  llvm::LLVMContext probeCtx;
  auto isSliceLocalGlobal = [&](mlir::LLVM::GlobalOp global) {
    return backend && isSharedMemoryGlobal(*backend, global, probeCtx);
  };

  LLVMDialectModuleSplitter splitter(std::move(module));
  unsigned outlineThreads =
      outlineSharedSubtrees
          ? llvm::hardware_concurrency().compute_thread_count()
          : 0;
  if (failed(splitter.plan(isSliceLocalGlobal, outlineThreads)))
    return mlir::failure();
  sharedFns = splitter.getSharedFunctions();

  size_t numSlices = splitter.getNumSlices();
  unsigned numSymbols = 0;
  for (size_t idx = 0; idx != numSlices; ++idx) {
    OwningOpRef<ModuleOp> slice = splitter.takeSlice(idx);
    LLVMModuleAndContext sliceModule;
    ErrorOrSuccess err = sliceModule.create(
        [&](LLVMContext &ctx) -> M::ErrorOr<std::unique_ptr<Module>> {
          std::unique_ptr<Module> llvmModule =
              translateModuleToLLVMIR(*slice, ctx);
          if (!llvmModule)
            return M::Error("could not translate slice to LLVM IR");
          if (numSlices > 1)
            llvmModule->removeModuleInlineAsm();
          return llvmModule;
        });
    if (err) {
      llvm::errs() << err.getError() << "\n";
      return mlir::failure();
    }
    std::optional<int64_t> moduleIdx;
    if (numSlices > 1)
      moduleIdx = idx;
    output([sliceModule = std::move(
                sliceModule)]() mutable { return std::move(sliceModule); },
           moduleIdx, numSymbols);
    numSymbols += splitter.getNumSymbols(idx);
  }
  return mlir::success();
}

/// Runs `passes`, in the syntax of `opt -passes`, on `module`.
static llvm::Error runPasses(llvm::Module &module, StringRef passes) {
  llvm::LoopAnalysisManager lam;
  llvm::FunctionAnalysisManager fam;
  llvm::CGSCCAnalysisManager cgam;
  llvm::ModuleAnalysisManager mam;
  llvm::PassBuilder pb(module.getContext());
  pb.registerModuleAnalyses(mam);
  pb.registerCGSCCAnalyses(cgam);
  pb.registerFunctionAnalyses(fam);
  pb.registerLoopAnalyses(lam);
  pb.crossRegisterProxies(lam, fam, cgam, mam);
  llvm::ModulePassManager mpm;
  if (llvm::Error err = pb.parsePassPipeline(mpm, passes))
    return err;
  mpm.run(module, mam);
  return llvm::Error::success();
}

namespace {
struct SplitModule {
  LLVMModuleAndContext module;
  std::optional<int64_t> idx;
  unsigned numFunctionsBase;
};
} // namespace

using PrintPartFn = llvm::function_ref<void(
    llvm::Module &, std::optional<int64_t>, std::optional<int64_t>)>;

/// Splits each of `modules` per function and prints the parts, holding and
/// dropping the functions in `sharedFns` as `ObjectCompiler` does.
static void splitPerFunctionAndDedup(MutableArrayRef<SplitModule> modules,
                                     SharedFunctions sharedFns,
                                     PrintPartFn print) {
  AsyncRT::CPUDeviceRef cpuDevice = AsyncRT::getOrCreateCPUDevice(
      AsyncRT::CPUDeviceSource::Test,
      AsyncRT::CPUDeviceOptions().withSingleThreaded());
  auto owners = std::make_shared<SharedFunctionOwners>(
      *cpuDevice, modules.size(), std::move(sharedFns));
  for (size_t idx = 0; idx != modules.size(); ++idx)
    owners->record(idx, getDefinedFunctions(*modules[idx].module));

  llvm::StringMap<llvm::GlobalValue::LinkageTypes> symbolLinkageTypes;
  for (size_t idx = 0; idx != modules.size(); ++idx) {
    SplitModule &splitModule = modules[idx];
    llvm::StringSet<> holdFns = owners->getSharedWithHigherSlices(
        idx, getDefinedFunctions(*splitModule.module));
    auto printPart =
        [&](llvm::unique_function<LLVMModuleAndContext()> produceModule,
            std::optional<int64_t> part,
            unsigned) { print(*produceModule(), splitModule.idx, part); };
    bool hold = !holdFns.empty();
    LLVMHeldParts heldParts;
    splitPerFunction(std::move(splitModule.module), printPart,
                     symbolLinkageTypes, splitModule.idx.value_or(0),
                     splitModule.numFunctionsBase, hold ? &holdFns : nullptr,
                     hold ? &heldParts : nullptr);
    if (!heldParts)
      continue;
    // Every module has recorded, so the callback runs right away.
    owners->afterHigherSlicesRecord(idx, std::move(holdFns),
                                    [&](const llvm::StringSet<> &dropFns) {
                                      heldParts(dropFns, printPart);
                                    });
  }
}

int main(int argc, char **argv) {
  CLOptions clOptions(argc, argv, true);

  // Override the default version printer.
  llvm::cl::SetVersionPrinter([](raw_ostream &os) {
    ProjectVersion version = getMojoVersion();
    os << "LLVM Module Split Tool:\n  ";
    os << "Mojo version: " << version.major << '.' << version.minor << '.'
       << version.patch << version.label << "\n  ";
    os << "Git SHA: " << version.revision << "\n  ";
    os << "Build config: " << version.buildType << "\n\n";

    // Print the host target config.
    llvm::sys::printDefaultTargetAndDetectedCPU(os);
    // Print all registered targets.
    llvm::TargetRegistry::printRegisteredTargetsForVersion(os);
  });

  // Enable command line options for various MLIR internals.
  llvm::cl::ParseCommandLineOptions(argc, argv);
  TraceProfiler tracer(clOptions.timeTrace, clOptions.timeTraceGranularity);
  bool llvmDialect =
      llvm::sys::path::extension(clOptions.inputFilename) == ".mlir";
  if (llvmDialect && clOptions.perFunctionSplit)
    return clOptions.options.reportError(
        "--per-func does not apply to an .mlir input");
  if (clOptions.perFunctionSplit && clOptions.dedupSharedFunctions) {
    return clOptions.options.reportError(
        "--dedup-shared-functions does not apply with --per-func");
  }

  std::unique_ptr<llvm::ToolOutputFile> output = nullptr;
  if (clOptions.outputPrefix == "-") {
    std::error_code error;
    output = std::make_unique<llvm::ToolOutputFile>(
        clOptions.outputPrefix, error, llvm::sys::fs::OF_None);
    if (error)
      exit(clOptions.options.reportError("Cannot open output file: '" +
                                         clOptions.outputPrefix +
                                         "':" + error.message()));
  }

  auto printModule = [&](llvm::Module &subModule, std::optional<int64_t> idx,
                         std::optional<int64_t> part) {
    if (clOptions.outputPrefix == "-") {
      output->os() << "##############################################\n";
      output->os() << "# [LLVM Module Split: ";
      if (idx)
        output->os() << "submodule " << *idx;
      else
        output->os() << "main module";
      if (part)
        output->os() << ", part " << *part;
      output->os() << "]\n";
      output->os() << "##############################################\n";
      output->os() << subModule;
      output->os() << "\n";
    } else {
      std::string outPath = clOptions.outputPrefix;
      if (idx)
        outPath += "." + std::to_string(*idx);
      if (part)
        outPath += ".part" + std::to_string(*part);
      outPath += ".ll";
      auto outFile = mlir::openOutputFile(outPath);
      if (!outFile) {
        exit(clOptions.options.reportError("Cannot open output file: '" +
                                           outPath + "."));
      }
      outFile->os() << subModule;
      outFile->keep();
      llvm::outs() << "Write llvm module to " << outPath << "\n";
    }
  };

  // With --dedup-shared-functions, the modules wait here until all are split.
  SmallVector<SplitModule> splitModules;
  SharedFunctions sharedFns;
  auto outputLambda =
      [&](llvm::unique_function<LLVMModuleAndContext()> produceModule,
          std::optional<int64_t> idx, unsigned numFunctionsBase) mutable {
        LLVMModuleAndContext subModule = produceModule();
        if (!clOptions.passes.empty()) {
          if (llvm::Error err = runPasses(*subModule, clOptions.passes)) {
            exit(clOptions.options.reportError("invalid --passes: " +
                                               toString(std::move(err))));
          }
        }
        if (clOptions.dedupSharedFunctions)
          splitModules.push_back({std::move(subModule), idx, numFunctionsBase});
        else
          printModule(*subModule, idx, std::nullopt);
      };
  auto printSplitModules = [&] {
    if (!clOptions.dedupSharedFunctions)
      return;
    splitPerFunctionAndDedup(splitModules, std::move(sharedFns), printModule);
  };

  if (llvmDialect) {
    if (failed(splitLLVMDialect(clOptions.inputFilename,
                                clOptions.outlineSharedSubtrees, outputLambda,
                                sharedFns)))
      return -1;
    printSplitModules();
    if (output)
      output->keep();
    return 0;
  }

  LLVMModuleAndContext module;
  ErrorOrSuccess err = module.create(
      [&](LLVMContext &ctx) -> M::ErrorOr<std::unique_ptr<Module>> {
        if (std::unique_ptr<Module> module =
                readModule(ctx, clOptions.inputFilename))
          return module;
        return M::Error("could not load LLVM file");
      });
  if (err) {
    llvm::errs() << err.getError() << "\n";
    return -1;
  }

  llvm::StringMap<llvm::GlobalValue::LinkageTypes> symbolLinkageTypes;
  if (clOptions.perFunctionSplit)
    splitPerFunction(std::move(module), outputLambda, symbolLinkageTypes);
  else {
    splitPerExported(
        std::move(module), outputLambda, symbolLinkageTypes,
        clOptions.outlineSharedSubtrees,
        llvm::hardware_concurrency().compute_thread_count(),
        [&](size_t, SharedFunctions shared) { sharedFns = std::move(shared); });
  }
  printSplitModules();

  if (output)
    output->keep();
  return 0;
}
