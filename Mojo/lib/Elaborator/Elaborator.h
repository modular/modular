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

#ifndef KGEN_ELABORATOR_ELABORATOR_H
#define KGEN_ELABORATOR_ELABORATOR_H

#include "ElaboratorHelper.h"
#include "IREvaluator.h"
#include "InterpreterCache.h"
#include "Mojo/HLCFDialect/HLCFOps.h"
#include "Mojo/Interpreter/BytecodeInterpreter.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/KGENParameters.h"
#include "Mojo/Support/CompilerProfiling.h"
#include "Mojo/ToolCommon/KGENPasses.h"
#include "Support/Compiler/Error.h"
#include "Support/Compiler/ErrorTree.h"
#include "Support/Threading/Shared.h"
#include "Support/Threading/ThreadLocalCache.h"
#include "mlir/Analysis/SymbolTableAnalysis.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/ThreadLocalCache.h"
#include "mlir/Transforms/Passes.h"

namespace M::KGEN {

//===----------------------------------------------------------------------===//
// ExpansionGraph
//===----------------------------------------------------------------------===//

/// This struct represents the expansion of a callgraph during elaboration.
struct ExpansionGraph {
  ExpansionGraph(AsyncRT::CPUDevice &cpuDevice)
      : worklistCh(AsyncRT::AsyncValueRef<AsyncRT::Chain>::allocate(cpuDevice)),
        quiesceChain(
            AsyncRT::AsyncValueRef<AsyncRT::Chain>::allocate(cpuDevice)) {}

  virtual ~ExpansionGraph();

  /// Increment the task count.
  void didAddTask();
  /// Decrement the task count.
  void didCompleteTask();

  /// Map from generator instantiation to expansion tree node.
  Shared<
      llvm::MapVector<std::pair<ParameterExprArrayAttr, GeneratorOpInterface>,
                      std::unique_ptr<ParamNode>>>
      nodes;

  /// The current number of tasks scheduled anywhere in the elaborator on the
  /// worklist.
  std::atomic<size_t> numWorkItems = 1;
  /// This chain is signalled when all active work items have completed. This is
  /// used to starve the workqueue before running evaluators, because evaluation
  /// cannot be reliably performed while the compiler is doing work on other
  /// threads.
  AsyncRT::AsyncValueRef<AsyncRT::Chain> worklistCh;

  /// Concrete functions added directly to the expansion graph.
  std::vector<std::unique_ptr<ImplNode>> elaboratedNodes;

  /// Number of outstanding resources created from this cpuDevice.
  std::atomic<size_t> numOutstandingResources = 1;
  /// If quiesce() has been called, the chain it returned. Otherwise null.
  AsyncValueRef<Chain> quiesceChain;

  // A flag to indicate whether we should erase the InstatnatedOpInterfaces
  // in the ImplNodes of this graph after elaboration is done.
  // Set to true if elaboration failed to erase those ops which are not tracked
  // in the MLIR module to avoid memory leak.
  bool eraseNodeInst = false;
};

//===----------------------------------------------------------------------===//
// Elaborator
//===----------------------------------------------------------------------===//

/// This class provides the elaborator, which constructs the expansion tree as
/// it walks the IR and specializes operations. This outputs IR that has been
/// fully specialized/concretized, with the appropriate functions
/// multi-versioned.
class Elaborator : public InterpreterCache {
public:
  /// Initialize the elaborator and its symbol table.
  Elaborator(SymbolTable &symtab, ParameterCollector::Analysis &paramCache,
             TargetInfoAttr target, const CompilationOptions &options,
             ElaboratorCompileAsmFn compileAsmFn,
             ElaboratorCompileOffloadFn compileOffloadFn,
             const ElaborateGeneratorsOptions &config);

  //===--------------------------------------------------------------------===//
  // IREvaluator Interface
  //===--------------------------------------------------------------------===//

  /// Concretize all non-parametric symbol references within the provided
  /// parameter expression. With `waitForFunctions`, elaboration of `parent`
  /// blocks until each referenced function is fully elaborated. Without it,
  /// `parent` only depends on those functions and gets their concrete names
  /// right away.
  ErrorTreeOr<Attribute> concretizeSymbolsWithin(Attribute value,
                                                 ImplNode *parent, Location loc,
                                                 bool waitForFunctions = true);

  /// Lookup an existing concrete function.
  InstantiatedOpInterface lookupInstantiatedOp(SymbolRefAttr symbol) {
    StringAttr name = cast<FlatSymbolRefAttr>(symbol).getAttr();
    // This has to be a reference because it is reassigned below.
    InstantiatedOpInterface &localResult = (*tlInsts)[name];
    if (!localResult) {
      localResult =
          concreteNodes.read([name](auto &map) { return map.at(name)->inst; });
    }
    return localResult;
  }

  ImplNode *lookupImplNode(SymbolRefAttr symbol) {
    StringAttr name = cast<FlatSymbolRefAttr>(symbol).getAttr();
    return concreteNodes.read([name](auto &map) { return map.at(name); });
  }

  /// Look up the node registered under the concrete function name `name`.
  ErrorTreeOr<ImplNode *> lookupConcreteFunctionNode(Location loc,
                                                     StringAttr name);

  /// Look up the callee symbol. If it's a FuncOp, return it. Otherwise,
  /// elaborate the generator or interface and return the first concrete
  /// implementation. Return none if the specialization is not ready yet.
  ErrorTreeOr<FuncOp> getConcreteFunction(ImplNode *parent, Location loc,
                                          FuncSymbolGenerator symbol);

  /// Resolve `node` to its concrete function on behalf of `parent`, going
  /// through the readiness/error protocol: return none if the node is not
  /// ready yet, its error if it failed to elaborate.
  ErrorTreeOr<FuncOp> concretizeCallee(ImplNode *parent, ParamNode *node,
                                       Location loc);

  /// Return the error for an expansion of `node` past the depth limit.
  ErrorTree getMaxDepthError(ParamNode *node);

  /// Look up the callee symbol, by generator or by concrete name, and return a
  /// reference to its concrete function. If the callee is not elaborated yet,
  /// dispatch its elaboration, track it as a dependency of `parent`, and
  /// return a reference to its concrete name. Never returns none.
  ErrorTreeOr<FuncSymbolGenerator>
  getConcreteFunctionReference(ImplNode *parent, Location loc,
                               FuncSymbolGenerator symbol);

  /// Make `parent` depend on `node`, which is not elaborated yet, without
  /// blocking `parent`: `parent` completes only after `node` does.
  void addNonblockingDependency(ImplNode *parent, Location loc,
                                ParamNode *node);

  /// Look up the callee symbol (for a struct generator). If elaboration is
  /// already in-progress or done, return the concrete symbol reference.
  /// Otherwise, dispatch an elaboration of the struct generator and immediately
  /// return the concrete symbol reference (the symbol may not exist yet, but
  /// its elaboration will have been scheduled).
  ErrorTreeOr<TypeInstanceRefAttr>
  getConcreteStructTypeReference(ImplNode *parent, Location loc,
                                 TypeGeneratorRefAttr genref);

  /// Look up the StructInstanceOp for a given TypeInstanceRefAttr. If
  /// elaboration is not yet done for the struct instance, set the parent node
  /// as a waiter on the struct instance node and return null.
  ErrorTreeOr<StructInstanceOp>
  getConcreteStructTypeInstance(ImplNode *parent, Location loc,
                                TypeInstanceRefAttr instref,
                                bool addWaiter = true);

  /// Add an owned function operation that should be appended to the moydule at
  /// the end of elaboration. This is where generated functions during
  /// elaboration should go.
  void addDeferredFunction(OwningOpRef<FuncOp> func);

  /// Get the target associated with this instance of the elaborator.
  TargetInfoAttr getTarget() const { return target; }
  /// Get the elaborator config.
  const ElaborateGeneratorsOptions &getOptions() const { return config; }

  /// Lookup and return a reference to a cached interpreter result in the
  /// current thread. Populates the value from the global cache if necessary.
  TypedAttr &lookupCachedInterpretation(FuncOp func,
                                        ParameterExprArrayAttr operands) {
    TypedAttr &tlValue = (*tlInterp)[{func, operands}];
    if (!tlValue) {
      tlValue = interpCache.read(
          [func, operands](auto &map) { return map.lookup({func, operands}); });
    }
    return tlValue;
  }
  /// Records an interpreter call for `--elaboration-stats`: one that spent
  /// `cpuNanos` interpreting `func`, or a cache hit without them. Appends to
  /// this thread's buffer; `flushInterpreterCalls` moves it to the shared
  /// vector, so recording takes no lock.
  void recordInterpreterCall(Location loc, FuncOp func,
                             std::optional<int64_t> cpuNanos) {
    if (!config.printStats)
      return;
    tlInterpreterCalls.get().push_back({loc, func.getSymNameAttr(), cpuNanos});
  }
  /// Moves this thread's buffered interpreter calls to the shared vector.
  /// Called where a unit of elaboration work ends, so every buffer is empty
  /// by the time the report prints.
  void flushInterpreterCalls() {
    if (!config.printStats)
      return;
    std::vector<InterpreterCallRecord> &buffer = tlInterpreterCalls.get();
    if (buffer.empty())
      return;
    interpreterCalls.modify([&](auto &calls) {
      calls.insert(calls.end(), buffer.begin(), buffer.end());
    });
    buffer.clear();
  }
  /// Write a cached interpreter result to the global cache if it does not
  /// already exist. Always returns the value that is in the cache.
  TypedAttr writeGlobalCachedInterpretation(FuncOp func,
                                            ParameterExprArrayAttr operands,
                                            TypedAttr value) {
    TypedAttr result = value;
    interpCache.modify([func, operands, value, &result](InterpreterMapTy &map) {
      auto [it, inserted] = map.insert({{func, operands}, value});
      if (!inserted)
        result = it->second;
    });
    if (result != value) {
      static std::mutex errsMutex;
      std::lock_guard<std::mutex> lock(errsMutex);
      llvm::errs() << "\nresult != value\n";
      llvm::errs() << "result: " << result << "\n";
      llvm::errs() << "value: " << value << "\n";
      llvm::errs() << "operands: " << operands << "\n";
      llvm::errs() << "\n";
      func->print(llvm::errs());
      llvm::errs() << "\n";
    }

    assert(result == value && "non-deterministic interpreter results");
    return result;
  }
  /// Interpret `func` on `operands` through the interpreter result cache.
  /// `interpret` runs on a miss and may replace `operands` (e.g. by
  /// concretizing symbols within it); the global cache is keyed on the final
  /// value. It returns the interpreted value, a null value to return
  /// uncached, or an error to propagate. Only successes are cached.
  ErrorTreeOr<TypedAttr> interpretWithCache(
      Location loc, FuncOp func, ParameterExprArrayAttr &operands,
      function_ref<ErrorTreeOr<TypedAttr>(ParameterExprArrayAttr &)>
          interpret) {
    ParameterExprArrayAttr lookupKey = operands;
    TypedAttr &cached = lookupCachedInterpretation(func, lookupKey);
    if (cached) {
      recordInterpreterCall(loc, func, /*cpuNanos=*/std::nullopt);
      return cached;
    }

    ErrorTreeOr<TypedAttr> result = interpret(operands);
    if (result.isError())
      return result.takeError();
    TypedAttr value = result.takeValue();
    if (!value)
      return TypedAttr();
    value = writeGlobalCachedInterpretation(func, operands, value);

    // Re-look up the slot: `interpret` may have run nested interpretations
    // that rehashed the thread-local cache, dangling the reference above.
    (*tlInterp)[{func, lookupKey}] = value;
    return value;
  }

  //===--------------------------------------------------------------------===//
  // Entry Point
  //===--------------------------------------------------------------------===//

  /// Given a list of primary generators (i.e. generators with no input
  /// parameters), run the elaborator. This will generate an expansion tree
  /// rooted on the module with base nodes for each primary generator. Once
  /// specialization completes we will be able to collect all the concrete
  /// implementations for each primary generator and handle any renaming or
  /// fixup that needs to happen to produce the output IR.
  LogicalResult run(ModuleOp theModule,
                    ArrayRef<std::pair<GeneratorOp, ParameterExprArrayAttr>>
                        primaryGenerators,
                    mlir::SymbolTableAnalysis &analysis);

private:
  //===--------------------------------------------------------------------===//
  // Utility Functions
  //===--------------------------------------------------------------------===//
  bool addConcreteFunc(FuncOp func, StringAttr name,
                       DenseMap<StringAttr, ImplNode *> &map) {
    auto inst = cast<InstantiatedOpInterface>(*func);
    auto node = std::make_unique<ImplNode>(inst, /*parent=*/nullptr,
                                           func.getBodyRegion());
    bool result = map.try_emplace(name, node.get()).second;
    g.elaboratedNodes.push_back(std::move(node));
    return result;
  }

  /// Once a concrete instance has finished specializing, finish processing the
  /// instance and call the verifier.
  void finalizeInstance(ImplNode *node);

  //===--------------------------------------------------------------------===//
  // Operation Processing
  //===--------------------------------------------------------------------===//

  /// Parameter constants are the only operation that can bridge the parameter
  /// domain into the cpuDevice domain. Use it to root concretization of nested
  /// symbol references.
  template <typename OpT>
  ElaborationState processParamConstantOp(ImplNode *parent, OpT op);

  /// Process a `kgen.param.apply` operation by concretizing its operands and
  /// callee and then invoking the interpreter.
  ElaborationState processParamApplyOp(ImplNode *inode, ParamApplyOp op,
                                       FuncOp func);

  /// Process a call op by binding any necessary input parameters from the
  /// symbol or the call and passing them on to processGeneratorUser.
  ElaborationState processCallOp(ImplNode *parent,
                                 GeneratorUserOpInterface call);

  /// Process a generator user. In general, this is anything that can call into
  /// a generator and might therefore need to be multi-versioned.
  ElaborationState processGeneratorUser(GeneratorUserOpInterface user,
                                        FuncSymbolGenerator calleeSymbol,
                                        ImplNode *parent);

  /// Process a comptime.if op by evaluating the condition and elaborating and
  /// inlining only the branch that was taken. If one of the branches had an
  /// early return, this will split the block after the return and avoid
  /// elaborating the rest of the function.
  ElaborationState processComptimeIfOp(ImplNode *parent, HLCF::ComptimeIfOp op);

  /// Process a comptime.for op by evaluating the sequence of induction
  /// variables and then instantiating the body for each value of the sequence.
  ElaborationState processComptimeForOp(ImplNode *parent,
                                        HLCF::ComptimeForOp op);

  //===--------------------------------------------------------------------===//
  // Worklist
  //===--------------------------------------------------------------------===//

  /// Signal the worklist to tell it a job has completed or has been taken off
  /// the workqueue.
  void signalWorklist() {
    if (g.numWorkItems.fetch_sub(1) == 1)
      g.worklistCh.copy().emplace();
  }
  /// This function is run by tasks that process nodes.
  void processImplNodeTask(ImplNode *node);
  /// Schedule an implementation node on the AsyncRT work queue.
  void scheduleImplNode(ImplNode *inode);
  /// Process the scopes within an implementation node. This function returns
  /// `success` if all scopes completed processing and the node is completely
  /// elaborated. If the function returns `failure`, that means elaboration of
  /// the node hit a suspension point and must halt before completion.
  LogicalResult processImplNode(ImplNode *inode);
  /// Complete processing of an implementation node. If all dependencies have
  /// been completed, this will process them, performing any required
  /// multi-versioning, and finalize and verify the function, unless an error
  /// has occurred.
  void completeImplNodeProcessing(ImplNode *inode);
  /// Process a worklist of ops. Returns error if processing the scope resulted
  /// in an error, returns `skipFrame` if the processing of the current scope
  /// scope should be pre-empted with a new scope, returns `skipNode` if
  /// processing the current implementation node should suspended.
  ElaborationState processScope(ImplNode *node, ImplNode::WorkItem &item);
  /// Process a single operation. Returns error if processing the scope resulted
  /// in an error, returns `skipFrame` if the processing of the current scope
  /// should be pre-empted with a new scope, returns `skipNode` if processing
  /// the current implementation node should be suspended.
  ElaborationState processOp(ImplNode *node, Operation *op);

  /// Process a CompileOffloadOp by replace its parametric attributes
  // to concrete values.
  ElaborationState processCompileOffload(ImplNode *node, CompileOffloadOp op);
  /// bundling CompileOffloadOps into one sliced Module.
  ErrorTreeOrSuccess bundleOffloadModules();

  ErrorTreeOrSuccess bundleCompileOffloadOp(CompileOffloadOp op,
                                            StringAttr name);

  /// Return the location of `op` as called from one host call path that
  /// reached it. The path ends at a node with no caller outside the path, or
  /// at a prelude call site when prelude frames are excluded.
  Location getOffloadLaunchLoc(CompileOffloadOp op);

  /// Process a deferred op by replacing it with an operation and attributes it
  /// stores.
  ElaborationState processDeferredOp(ImplNode *node, DeferredOp op);

  //===--------------------------------------------------------------------===//
  // Specialization
  //===--------------------------------------------------------------------===//

  ParamNode *getOrCreateNode(ParameterExprArrayAttr values,
                             GeneratorOpInterface gen, size_t depth);

  /// Request specialization of the generator at `genNode`. If the node is ready
  /// complete, then the function returns `advance` and the concrete functions
  /// can be retrieved from the node. Otherwise, the function returns
  /// `skipNode`, indicating that elaboration of the current function should be
  /// suspended.
  ElaborationState specializeGenerator(ImplNode *inode, ParamNode *genNode,
                                       Location from, bool addWaiter);

  /// Instantiate a generator reference by retrieving the concrete
  /// implementations of a reference. `inputParamKey` is populated only for a
  /// callee named by its generator, not one named by its concrete name.
  std::pair<ElaborationState, ImplNode *> instantiateGeneratorReference(
      ImplNode *parent, Operation *user, FuncSymbolGenerator calleeSymbol,
      ParameterExprArrayAttr &inputParamKey, GeneratorOpInterface &gen,
      function_ref<bool(ParamNode *)> shouldWait = [](ParamNode *) {
        return true;
      });
  /// Given a user of a completed parameter node, collect concrete
  /// implementations whose bindings are consistent with the current node.
  FailureOr<ImplNode *> collectConcreteImplementations(Location loc,
                                                       ImplNode *parent,
                                                       ParamNode *calleeNode);

  /// Wrap the error of `calleeNode`, which failed to elaborate, as the error at
  /// `loc` where it is referenced.
  ErrorTree getCallExpansionError(Location loc, ParamNode *calleeNode,
                                  ErrorTree cause);

  /// Before any node of a broken SCC finalizes, set an error on each node that
  /// calls an errored node, directly or through other nodes of the SCC.
  void propagateSCCErrors(ArrayRef<ParamNode *> nodes);

  /// Attempt to diagnose concrete recursion and break recursion where possible.
  /// Return true if recursion was broken at least once. The "generation" is
  /// used to know whether a visited flag is valid. It must be at least 1,
  /// because the initial generation is always 0.
  bool diagnoseAndBreakRecursion(unsigned generation,
                                 ArrayRef<ParamNode *> roots);

  bool checkCodeGenUnreachable(ModuleOp module,
                               DenseSet<StringAttr> &usedSymbols,
                               ErrorLimit &errorLimit, SymbolTable &symtab);

  //===--------------------------------------------------------------------===//
  // Fields
  //===--------------------------------------------------------------------===//

  /// The target we are compiling code for.
  TargetInfoAttr target;
  /// The compilation options.
  const CompilationOptions &options;

  /// The elaborator config.
  ElaborateGeneratorsOptions config;

  /// What each `comptime for` produced, when `config.printStats` is set.
  Shared<std::vector<ComptimeForRecord>> comptimeForStats;
  /// Every interpreter call, when `config.printStats` is set.
  Shared<std::vector<InterpreterCallRecord>> interpreterCalls;
  /// This thread's buffered interpreter calls, drained by
  /// `flushInterpreterCalls`.
  mlir::ThreadLocalCache<std::vector<InterpreterCallRecord>> tlInterpreterCalls;

  /// This is the symbol table of the new module.
  /// Map from name to op + concrete function to implementation node.
  Shared<DenseMap<StringAttr, ImplNode *>> concreteNodes;

  mlir::ThreadLocalCache<DenseMap<StringAttr, InstantiatedOpInterface>> tlInsts;

  /// This is used to cache interpreter invocations across the elaborator.
  using InterpreterMapTy =
      DenseMap<std::pair<FuncOp, ParameterExprArrayAttr>, TypedAttr>;
  Shared<InterpreterMapTy> interpCache;
  mlir::ThreadLocalCache<InterpreterMapTy> tlInterp;

  /// This symbol table allows efficient lookups across the module.
  SymbolTable &oldSymTab;

  /// The environment defines the module is being elaborated with.
  EnvAttr env;

  /// Hash table of known ParameterUseDefGraphs. This ensures we only compute a
  /// graph once for each generator. This is extra state generated by
  /// specializeGenerator that is *required for correctness* - this will cause
  /// issues with caching (though it would be easy to simply recompute) unless
  /// we create a ParametricNode or something we can use to store these in a
  /// proper data structure.
  Shared<DenseMap<GeneratorOpInterface, std::unique_ptr<ParameterUseDefGraph>>>
      knownGraphs;

  /// The AsyncRT cpuDevice instance to use.
  AsyncRT::CPUDevice &cpuDevice;

  /// The callgraph being expanded.
  ExpansionGraph g;

  /// This is the cached parameter collector analysis.
  ThreadLocalCache<ParameterCollector::Analysis> paramCache;

  /// Callbacks to use for JIT functionalities.
  ElaboratorCompileAsmFn compileAsmFn;

  /// Callbacks to use for bundling offload functions.
  ElaboratorCompileOffloadFn compileOffloadFn;

  /// Deferred generated symbols to append to the module.
  SmallVector<FuncOp> deferredSymbols;

  /// Bundled offload functions for different targets.
  Shared<llvm::MapVector<TargetInfoAttr, OffloadInfo>> targetOffloadInfos;

  Shared<llvm::SetVector<CompileOffloadOp>> compileOffloadOps;

  /// The node whose instance holds each op in `compileOffloadOps`.
  Shared<DenseMap<Operation *, ParamNode *>> compileOffloadNodes;

  /// call instantiation graph where
  /// the keys are each ParamNode
  /// the values are each ParamNode's caller's ParamNode and the location
  /// where the call happens (i.e. parent in the call instantiation graph).
  Shared<DenseMap<ParamNode *, DenseMap<ParamNode *, std::vector<Location>>>>
      callInstantiationGraph;

  friend class IREvaluator;
};

} // namespace M::KGEN

#endif // KGEN_ELABORATOR_ELABORATOR_H
