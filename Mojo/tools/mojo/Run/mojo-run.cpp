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

#include "mojo-run.h"
#include "../Common/Compilation.h"
#include "../Common/XlinkerResolution.h"

#include "AsyncRT/CompilerSupport/Context.h"
#include "AsyncRT/Runtime/CPUDevice.h"
#include "Init/Init.h"
#include "Mojo/Compiler/KGENCompiler.h"
#include "Mojo/Compiler/ObjectCompiler.h"
#include "Mojo/ExecutionEngine/JIT/StaticArchiveLayer.h"
#include "Mojo/KGENDialect/KGENInterfaces.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/MojoParser/EntryPoint.h"
#include "Mojo/POPDialect/POPTypes.h"
#include "Mojo/Support/CompilerProfiling.h"
#include "Mojo/Support/Configuration.h"
#include "Mojo/Support/Constants.h"
#include "Mojo/ToolCommon/CompilationOptions.h"
#include "Mojo/ToolCommon/InitAllDialects.h"
#include "Support/Compiler/Diags.h"
#include "Support/Config.h"
#include "Support/CrashReporting/CrashReporting.h"
#include "Support/DebugInfoDialect/IR/DebugInfoDialect.h"
#include "Support/Driver/DiagnosticFormat.h"
#include "Support/Driver/DriverSupport.h"
#include "Support/Driver/OptionMarshalling.h"
#include "Support/LLVMForwardDecls.h"
#include "Support/LogicalResult.h"
#include "Support/MDialect/MAttrs.h"
#include "Target/TargetTraits.h"

#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Support/Timing.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "llvm/Option/ArgList.h"
#include "llvm/Option/OptTable.h"
#include "llvm/Option/Option.h"
#include "llvm/Support/CrashRecoveryContext.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/Signals.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Target/TargetMachine.h"

#include <optional>
#include <signal.h>
#include <unistd.h>

#ifdef __linux__
#include <sys/prctl.h>
#endif

#ifdef KGEN_ENABLE_PASS_OPTIONS
#include "Mojo/ToolCommon/CLOptions.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Process.h"
#endif // KGEN_ENABLE_PASS_OPTIONS

using namespace M;
using namespace KGEN;
using namespace mlir;

//===----------------------------------------------------------------------===//
// Command line argument parsing
//===----------------------------------------------------------------------===//

#define DRIVER_OPTIONS_PATH "Run/RunOptions.inc"
#include "Run/RunOptionsHelpTexts.inc"
#include "Support/Driver/OptTable.inc"

static void expandMarshalledOptions(const llvm::opt::InputArgList &args,
                                    State &state, DriverOptions &driverOptions,
                                    FrontendOptions &frontendOptions,
                                    CompilationOptions &compilationOptions,
                                    TargetArgs &targetArgs,
                                    MarshallingErrors &errors) {
#define MOJO_OPTION_WITH_MARSHALLING(...)                                      \
  PARSE_OPTION_WITH_MARSHALLING(args, errors, __VA_ARGS__)
#include "Run/RunOptions.inc"
#undef MOJO_OPTION_WITH_MARSHALLING
}

/// Parses the command line arguments from the given `state` object.
/// Command line argument parsing is unique for this command:
///
/// - For all arguments passed in *before* the input argument ("Foo.mojo", for
///   example), we parse those "normally." That is, `--help` prints the command
///   help text, unrecognized options cause a failure, and recognized options
///   impact the behavior of the command.
/// - We ignore all arguments passed in *after* the input argument, and instead
///   just pass those along verbatim to the underlying Mojo program. This
///   includes options like `--help`, since the user may be invoking
///   `mojo MyHelpfulProgram.mojo --help` in order to print the program's help
///   text.
///
/// As a result, this function has 2 results:
/// 1. Its return value: either an integer exit code signaling that program
///    execution should exit immediately with that code, or nullopt, signifying
///    program execution should continue.
/// 2. `args`: the command line arguments preceding and including the input
///    argument ("Foo.mojo" from the example above).
static std::optional<int> parseArgs(State &state, llvm::opt::InputArgList &args,
                                    llvm::SourceMgr &sourceManager,
                                    DriverOptions &driverOptions,
                                    CompilationOptions &compilationOptions,
                                    FrontendOptions &frontendOptions,
                                    MLIRContext &ctx, TargetInfoAttr &target,
                                    const options::Table &optTable) {
  if (std::optional<int> exitCode = state.parseArguments(
          optTable, options::helpTexts(), args, /*stopAtFirstInput=*/true))
    return exitCode;

  ErrorOr<CommonParseResult> result = parseCommonMojoArguments(
      state, args, sourceManager, ctx, expandMarshalledOptions);
  if (failed(result))
    return state.reportError(result.getError());

  if (result->exitCode)
    return *result->exitCode;

  // Extract results.
  driverOptions = std::move(result->driverOptions);
  compilationOptions = std::move(result->compilationOptions);
  frontendOptions = std::move(result->frontendOptions);
  target = std::move(result->target);
  return {};
}

//===----------------------------------------------------------------------===//
// Mojo program execution
//===----------------------------------------------------------------------===//

/// Executes the given module's `main` function, or returns an error indicating
/// why it could not be executed. If the program crashes, reports the crash and
/// terminates the process with the program's signal.
static ErrorOrSuccess executeMain(const State &state, ExecutionEngine &engine,
                                  ArrayRef<const char *> arguments) {
  auto runFn = [arguments](void *fnPtr) -> ErrorOrSuccess {
    using FnType = int (*)(int, const char *const *);

    pid_t pid = getpid();
    int result = ((FnType)fnPtr)(arguments.size(), arguments.data());
    // A forked child has none of this process's threads, so it cannot run the
    // teardown, which joins them.
    if (getpid() != pid)
      _exit(result);
    if (result)
      return Error("execution exited with a non-zero result: " + Twine(result));
    return M::success();
  };
  // Crashpad must not report the program's crashes as `mojo`'s. Reporting stays
  // suspended through the rest of the process if the program calls exit(), and
  // on the crash path below. This comes before crc.Enable() because, on a
  // thread with no recovery context, the recovery handler falls back to the
  // signal handlers it replaced.
  M::suspendCrashReporting();
  llvm::CrashRecoveryContext crc;
  crc.Enable();
  ErrorOrSuccess result;
  if (crc.RunSafely(
          [&]() { result = engine.runProgram("exec", "main", runFn); })) {
    M::resumeCrashReporting();
    return result;
  }

  // With JIT compilation, printed stack trace is not useful. Recommend user
  // to use build + run mode to get symbolicated stack trace.
  state.reportError("execution crashed\nTo get a symbolicated stack trace, "
                    "compile your program using `mojo build` with debug info "
                    "enabled (e.g., `-debug-level=line-tables`) and execute it "
                    "separately.");
  // A parent process must see the same wait status as for a `mojo build`
  // binary. The runtime teardown is skipped, because it is not safe after a
  // crash: in a forked child, the runtime's worker threads do not exist.
#ifdef __linux__
  // A core of `mojo` holds the compiler, not the program, and writing one can
  // take over a minute: the process maps gigabytes, and a piped `core_pattern`
  // makes the kernel wait for the dump to finish before the process exits.
  prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
#endif
  llvm::CrashRecoveryContext::throwIfCrash(crc.RetCode);
  return Error("execution crashed with exit code " + Twine(crc.RetCode));
}

/// Ensures that the context's profiler, if there is one, copies any outstanding
/// references into its own arena so that the profiler is fully self-contained.
static void internTimeTraceProfile(M::Context &maxContext) {
  std::optional<TimeTraceProfiler> &profilerOr =
      maxContext.get<AsyncRT::CPUDevice>()->getProfiler();
  if (profilerOr)
    profilerOr->intern();
}

/// Given a module representing a Mojo program, and a set of `arguments` to pass
/// along to that program, initializes an execution engine and executes the
/// program. Returns a successful exit code if the program was executed
/// successfully, and an unsuccessful exit code otherwise.
static int executeModule(
    const State &state, AsyncRT::CPUDevice &cpuDevice, MLIRContext &context,
    const CompilationOptions &options, OwningOpRef<ModuleOp> module,
    TargetInfoAttr target, ArrayRef<const char *> arguments,
    M::Context &maxContext, ArrayRef<std::string> additionalLibraries,
    MLIRPassTiming &mlirTiming, ElaborationStatsReport &elaborationStats,
    LLVMPassTiming &llvmTiming) {
  PassManagerConfigOptions pmOptions = mlirTiming.passManagerOptions();

  // Compile the Mojo module to the end of the KGEN pipeline.
  KGENCompiler compiler(context, options, pmOptions);
  if (ErrorOrSuccess err = compiler.runKGENPipeline(*module, target))
    return state.reportError(err.getError());

  // Validate that `main` was defined in the module.
  SymbolTable symtab(*module);
  ExportMap exports = getExportedSymbols(*module);
  if (exports.find(StringAttr::get(&context, "main")) == exports.end())
    return state.reportError("module does not define a `main` function");

  // Create the object compiler and compile the module to an archive.
  auto objCompilerOr =
      ObjectCompiler::create(kMojoCacheBaseDirName, options,
                             /*isJIT=*/true, context, pmOptions);
  if (failed(objCompilerOr))
    return state.reportError(objCompilerOr.getError());
  ObjectCompiler &objCompiler = **objCompilerOr;

  // Extract and set bitcode libraries from the module before compilation.
  if (auto arrayAttr =
          module->getOperation()->getAttrOfType<LLVMBitcodeLibArrayAttr>(
              LLVMBitcodeLibArrayAttr::getBitcodeLibsAttrName()))
    arrayAttr.externalize(objCompiler.getBitcodeLibs());

  ErrorOr<BufferRef> archiveOr = objCompiler.emitArchive(std::move(module));
  if (failed(archiveOr))
    return state.reportError(archiveOr.getError());

  // Setup the execution engine.
  ExecutionEngineOptions eeOptions;
  if (options.debugLevel != CompilationOptions::kNoDebug)
    eeOptions.registerDebugPlugins = true;
  for (const std::string &libPath : additionalLibraries)
    eeOptions.libraryPaths.emplace_back(libPath);
  ErrorOr<std::unique_ptr<ExecutionEngine>> execEngineOr =
      initializeExecutionEngine(context, options, std::move(eeOptions),
                                /*isJIT=*/true);
  if (failed(execEngineOr))
    return state.reportError(execEngineOr.getError());
  ExecutionEngine &engine = **execEngineOr;

  // Load the compiled archive into the execution engine.
  if (ErrorOrSuccess err =
          engine.addIfAbsent<StaticArchiveLayer>("exec", archiveOr.takeValue()))
    return state.reportError(err.getError());

  ErrorOr<CompiledFunc> funcOr = engine.lookup("main");
  if (failed(funcOr))
    return state.reportError(funcOr.getError());

  // Compilation is over, so report the pass timings now: the program below
  // may run for a long time, and may never return here at all.
  mlirTiming.finish();
  elaborationStats.finish();
  llvmTiming.finish();

  // Finally, execute the 'main' function of the Mojo program.
  CompilerTimeTraceScope traceScope("execute-main");
  ErrorOrSuccess result = executeMain(state, engine, arguments);
  if (failed(result))
    return state.reportError(result.getError());

  // If the context contains a profiler, invoke profiler->intern()
  // before we kill the context.
  internTimeTraceProfile(maxContext);
  return EXIT_SUCCESS;
}

/// Given the path to a Mojo source file, opens that file, compiles it, and
/// executes it. Returns an integer representing a successful exit code if
/// the source file could be compiled and if it executed without raising an
/// error, otherwise returns a failure code.
static int run(const State &subcommandState) {
  // Parse arguments.
  State state = subcommandState;
  options::Table optTable;
  llvm::opt::InputArgList args;
  llvm::SourceMgr sourceManager;
  DriverOptions driverOptions;
  CompilationOptions options;
  FrontendOptions frontendOptions;
  MLIRContext mlirCtx{MLIRContext::Threading::DISABLED};
  configureKGENContext(&mlirCtx);
  TargetInfoAttr target;
  if (std::optional<int> exitCode =
          parseArgs(state, args, sourceManager, driverOptions, options,
                    frontendOptions, mlirCtx, target, optTable))
    return *exitCode;

#ifdef KGEN_ENABLE_PASS_OPTIONS
  const char *cKGENOptions = "KGEN_OPTIONS";
  KGEN::KGENPassCLOptions::registerOptions();
  llvm::cl::ParseCommandLineOptions(0, &cKGENOptions, "", nullptr, nullptr,
                                    cKGENOptions);
#endif // KGEN_ENABLE_PASS_OPTIONS

  warnBuildingForDebugWithDebugBuiltCompiler(state, options.debugLevel);

  // Declared first so it outlives both timing objects, which write their
  // reports into it from their destructors.
  TimingReportSink timingReport;
  if (ErrorOrSuccess err = timingReport.configure(driverOptions))
    return state.reportError(err.getError());

  // Before the CPU device, because the option pins the thread count to one;
  // before the MLIR timing, so the MLIR report comes out first.
  LLVMPassTiming llvmTiming;
  llvmTiming.configure(driverOptions, options, timingReport);

  ElaborationStatsReport elaborationStats;
  elaborationStats.configure(options, timingReport);

  ParserStatsReport parserStats;
  parserStats.configure(options, timingReport);

  AsyncRT::CPUDeviceOptions cpuDeviceOptions;
  configureCPUDeviceOptions(cpuDeviceOptions, options);

  // Create our context (including the cpuDevice).
  ErrorOr<ContextRef> ctxOr = Init::createContext(
      "mojo", Init::Options().withCPUDeviceOptions(cpuDeviceOptions), "run");
  if (ctxOr.isError())
    return state.reportError(ctxOr.getError());
  ContextRef ctx = std::move(*ctxOr);
  registerContext(mlirCtx, ctx);

  // Lower the input file to an MLIR module.
  AsyncRT::CPUDevice &cpuDevice = *ctx->get<AsyncRT::CPUDevice>();
  mlir::SourceMgrDiagnosticHandler sourceMgrHandler(sourceManager, &mlirCtx);
  ScopedMLIRWarningHandler warningHandler(&mlirCtx,
                                          frontendOptions.disableWarnings,
                                          frontendOptions.warningsAsErrors);

  // The timing shows the parse, the passes, and the code generation.
  MLIRPassTiming timing;
  if (ErrorOrSuccess err = timing.configure(driverOptions, timingReport))
    return state.reportError(err.getError());

  ErrorOr<OwningOpRef<ModuleOp>> moduleOp = invokeMojoParser(
      state, driverOptions, /*tagEnvironment=*/true, options, frontendOptions,
      &mlirCtx, cpuDevice, &timing.rootScope(),
      [&](const FrontendOptions &parserOptions, mlir::TimingScope &ts) {
        return LIT::importMojoFile(ctx, sourceManager, &mlirCtx, options,
                                   parserOptions, ts);
      });
  // The program may never return to this function, so report the parse now.
  parserStats.finish();
  if (failed(moduleOp))
    return state.reportError(moduleOp.getError());

  if (!moduleOp.get()->getOperation()) {
    // Only --experimental-fixit returns a null module (after applying fixes).
    // --experimental-export-fixit continues normal execution after writing
    // YAML.
    assert(driverOptions.applyFixIts);
    return EXIT_SUCCESS;
  }

  // Resolve any user-supplied `-Xlinker` flags into shared libraries the JIT
  // should load. `mojo run` has no native linker — the program is JIT'd in
  // process — so `-Xlinker -L<dir> -Xlinker -l<name>` is translated into a
  // set of dlopen-able paths rather than passed verbatim to a system linker.
  //
  // The configured shared libraries are resolved the same way: `mojo build`
  // puts them on the link line, so the JIT has to dlopen them for the same
  // symbols to resolve. The AsyncRT Mojo bindings reach a JIT'd program only
  // this way now — they used to be satisfied out of the compiler's own process
  // image, back when it linked them itself.
  SmallVector<std::string> linkerArgs;
  if (ErrorOr<MojoConfig> configOr = MojoConfig::open(); !configOr.isError()) {
    SmallVector<StringRef> configuredLibs;
    configOr->appendSharedLibraryLinkArgs(configuredLibs);
    for (StringRef arg : configuredLibs) {
      // A clang driver passthrough token; the resolver reads the flags it
      // wraps, and would warn about the token itself.
      if (arg != "-Xlinker")
        linkerArgs.emplace_back(arg.str());
    }
  }
  llvm::append_range(linkerArgs, args.getAllArgValues(options::OPT_Xlinker));
  KGEN::TargetTraitsRegistry::get().appendHostLinkArgs(
      options.targetAccelerator, linkerArgs);

  SmallVector<std::string> additionalLibraries =
      resolveXlinkerLibraries(state, linkerArgs);

  // Assert that we've parsed all command line arguments.
  state.assertNoUnusedArguments(args);

  // Execute the Mojo program.
  int result = executeModule(
      state, cpuDevice, mlirCtx, options, moduleOp.takeValue(), target,
      state.arguments.slice(args.getLastArg(options::OPT_INPUT)->getIndex()),
      *ctx, additionalLibraries, timing, elaborationStats, llvmTiming);
  if (result != EXIT_SUCCESS)
    return result;

  // Check if any warnings were promoted to errors via -Werror.
  return warningHandler.wasErrorEmitted() ? EXIT_FAILURE : EXIT_SUCCESS;
}

void M::registerRunSubcommand(SubcommandRegistry &registry) {
  registry.addCallback("run", run);
}
