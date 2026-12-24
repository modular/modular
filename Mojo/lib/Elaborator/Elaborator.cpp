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
//
// This file contains core logic to parameterized generators into concrete
// function implementations.
//
//===----------------------------------------------------------------------===//

#include "Elaborator.h"
#include "ElaboratorHelper.h"
#include "IREvaluator.h"
#include "ParametricElaborator.h"

#include "AsyncRT/CompilerSupport/Context.h"
#include "AsyncRT/Runtime/ForkJoin.h"
#include "Mojo/HLCFDialect/HLCFDialect.h"
#include "Mojo/HLCFDialect/HLCFOps.h"
#include "Mojo/KGENDialect/KGENUtils.h"
#include "Mojo/LITDialect/LITUtils.h"
#include "Mojo/POPDialect/POPOps.h"
#include "Mojo/Support/CompilerProfiling.h"
#include "Mojo/Support/NameMangling.h"
#include "Mojo/ToolCommon/CLOptions.h"
#include "Mojo/ToolCommon/KGENPasses.h"
#include "Mojo/ToolCommon/MLIROpFString.h"
#include "Mojo/TransformUtils/EliminateDeadSymbolUtils.h"
#include "Mojo/TransformUtils/ManglingUtils.h"
#include "Support/Compiler/DiagnosticHandler.h"
#include "Support/Compiler/Error.h"
#include "Support/Compiler/Threading.h"
#include "Support/DebugInfoDialect/IR/DebugInfoAttrs.h"
#include "Support/DebugInfoDialect/IR/DebugInfoOps.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Support/DebugStringHelper.h"
#include "llvm/ADT/SCCIterator.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringExtras.h"

using namespace M;
using namespace KGEN;
using namespace AsyncRT;

/// Short living attribute that is needed to set on KGEN::FuncOp or
/// KGEN::DeclareRegeionOp. This attribute will be converted to LLVM attributes
/// after concretization and will be removed from the operation, therefore won't
/// survive Elaborator.
static constexpr StringRef kFnAttrsAttrName = "kgen.elaborator.fn_attrs";
static constexpr StringRef kFnArgAttrsAttrName = "kgen.elaborator.fn_arg_attrs";

//===----------------------------------------------------------------------===//
// InterpreterCache
//===----------------------------------------------------------------------===//

ErrorTreeOr<const FunctionIRBytecode *>
ConcreteFunction::CompiledRegion::compileIfNecessary(Region &region,
                                                     TargetInfoAttr target,
                                                     bool optimize) {
  // Try to minimize writer contention by checking quickly if the region is
  // already compiled.
  if (compiled)
    return &*bytecode.get();

  // Let in only one thread at a time.
  using Result = ErrorTreeOr<const FunctionIRBytecode *>;
  return bytecode.modify([&](auto &bc) -> Result {
    // If another thread got in here first, just exit.
    if (compiled)
      return &*bc;

    auto func = cast<FuncOp>(region.getParentOp());
    CompilerTimeTraceScope traceScope(
        "compileBytecode", [func] { return FuncOp(func).getSymName().str(); });

    // If the compilation mode is -O0, quickly optimize the function.
    if (optimize) {
      clone = func.clone();
      func = *clone;
      mlir::PassManager mgr(clone->getContext());
      mgr.enableVerifier(false);
      mgr.addPass(createCanonicalizer());
      mgr.addPass(createSROA());
      mgr.addPass(createMem2Reg());
      mgr.addPass(createCanonicalizer());
      mgr.addPass(mlir::createCSEPass());
      (void)mgr.run(*clone);
    }

    ErrorTreeOr<FunctionIRBytecode> result =
        FunctionIRBytecode::compile(func.getBodyRegion(), target);
    if (result.isError())
      return result.takeError();
    bc.emplace(result.takeValue());
    compiled = true;
    return &*bc;
  });
}

//===----------------------------------------------------------------------===//
// ExpansionGraph
//===----------------------------------------------------------------------===//

ImplNode::ImplNode(ParamNode *parent)
    : ImplNodeBase(parent->gen.getBodyRegion()), parent(parent) {}

[[maybe_unused]] static std::mutex &getGlobalMutex() {
  static std::mutex mutex;
  return mutex;
}

void ImplNode::setToError(ErrorTree &&err) { setFirstError(std::move(err)); }

void ParamNode::emplace() {
  if (done.exchange(DoneState::DONE) == DoneState::NOT_DONE)
    paramCh.copy().emplace();
}

void ParamNode::setToError() {
  if (done.exchange(DoneState::ERROR) == DoneState::NOT_DONE) {
    state.markDone();
    paramCh.copy().emplace();
  }
}

void ParamNode::andThenAsync(AsyncValue::Waiter &&waiter) {
  expansionGraph->didAddTask();
  paramCh.andThenAsync([waiter = std::move(waiter), this]() mutable {
    waiter();
    expansionGraph->didCompleteTask();
  });
}

ExpansionGraph::~ExpansionGraph() {
  auto resetState = llvm::scope_exit([&] {
    if (eraseNodeInst) {
      for (auto &[_, node] : nodes.get())
        node->impl.inst.erase();
    }
  });

  if (--numOutstandingResources == 0) {
    quiesceChain.copy().emplace();
    return;
  }

  // If we have outstanding tasks at destruction time, set all outstanding
  // tasks to the error state and await completion.
  for (auto &[key, node] : nodes.get())
    node->setToError();
  AsyncRT::await(quiesceChain);
}

void ExpansionGraph::didCompleteTask() {
  if (--numOutstandingResources == 0)
    quiesceChain.copy().emplace();
}

void ExpansionGraph::didAddTask() { ++numOutstandingResources; }

ErrorTreeOr<ImplNode *> ParamNode::getFirstConcreteNode() {
  if (auto err = impl.copyError())
    return ErrorTree(gen.getLoc(), "function instantiation failed",
                     std::move(*err));
  return &impl;
}

ErrorTreeOr<FuncOp> ParamNode::getFirstConcreteFunc() {
  ErrorTreeOr<ImplNode *> impl = getFirstConcreteNode();
  if (impl.isError())
    return impl.takeError();
  FuncOp func = dyn_cast<FuncOp>(*impl.takeValue()->inst);
  assert(func && "concrete instance not a FuncOp");
  return func;
}

ErrorTreeOrSuccess ParamNode::collectErrorsOrSuccess() {
  if (auto err = impl.copyError())
    return ErrorTree(gen.getLoc(), "function instantiation failed",
                     std::move(*err));
  return success();
}

#define HANDLE_EVALUATOR_CONC(VAR, INODE, LOC, EXPR)                           \
  do {                                                                         \
    auto exprResult =                                                          \
        (INODE)->getEvaluator().concretizeParameterExpr(INODE, LOC, EXPR);     \
    if (exprResult.isError()) {                                                \
      (INODE)->setToError(exprResult.takeError());                             \
      return ElaborationState::error();                                        \
    }                                                                          \
    if (!*exprResult)                                                          \
      return ElaborationState::skipNode();                                     \
    VAR = *exprResult;                                                         \
  } while (0)

//===----------------------------------------------------------------------===//
// processParamDeclareOp
//===----------------------------------------------------------------------===//

/// Process a param.declare op by setting its parameter value in the provided
/// evaluator.
static ElaborationState processParamDeclareOp(ImplNode *inode,
                                              ParamDeclareOp op) {
  // Simplify the input expression.
  Attribute value;
  HANDLE_EVALUATOR_CONC(value, inode, op.getLoc(), op.getValue());

  // Bind it to the parameter declaration it is setting.
  inode->getEvaluator().setDeclBinding(op.getParamDecl(),
                                       cast<TypedAttr>(value));

  // The kgen.param.declare operation serves no other purpose: remove it.
  op->erase();
  return ElaborationState::advance();
}

//===----------------------------------------------------------------------===//
// processRebindOp
//===----------------------------------------------------------------------===//

static ElaborationState processRebindOp(ImplNode *inode, RebindOp op) {
  if (!op.getInput()) {
    // FIXME MOCO-2053: This should be an error.
    // This rebind op was removed, but is still traversed due to flaw in
    // ParameterUseDefGraph's collect function.
    // Mojo/stdlib/test/cpuDevice/test_locks.mojo
    return ElaborationState::advance();
  }
  Type outType;
  HANDLE_EVALUATOR_CONC(outType, inode, op.getLoc(), op.getType());
  Type inType;
  HANDLE_EVALUATOR_CONC(inType, inode, op.getLoc(), op.getInput().getType());
  if (outType != inType) {
    inode->setToError(ErrorTree(
        op.getLoc(), "error: rebind input type '" + mlir::debugString(inType) +
                         "' does not match result type '" +
                         mlir::debugString(outType) + "'"));
    return failure();
  }
  op.replaceAllUsesWith(op.getOperand());
  op.erase();
  return ElaborationState::advance();
}

//===----------------------------------------------------------------------===//
// processParamAssertOp
//===----------------------------------------------------------------------===//

/// Process a param.assert op by folding its parameter expression and checking
/// its constraint. Returns the appropriate error if the constraint failed.
static ElaborationState processParamAssertOp(ImplNode *inode,
                                             ParamAssertOp op) {
  // Check the condition expression.
  Attribute value;
  HANDLE_EVALUATOR_CONC(value, inode, op.getLoc(), op.getCond());

  // If the constraint evaluated to false then the assert fails.
  auto resultBool = cast<SIMDAttr>(value);
  if (!resultBool.getAsBool()) {
    // Evaluate the string to report it.
    HANDLE_EVALUATOR_CONC(value, inode, op.getLoc(), op.getMessage());
    inode->setToError(
        ErrorTree(op.getLoc(),
                  "constraint failed: " + cast<StringAttr>(value).getValue()));
    return failure();
  }

  // The kgen.param.assert op serves no further purpose, so we can remove it.
  op->erase();
  return ElaborationState::advance();
}

//===----------------------------------------------------------------------===//
// processGenericOp
//===----------------------------------------------------------------------===//

/// Convert llvm metadata array attrs into dicts by treating every pair of
/// attributes in the array as (key, value) pairs, where the key is always a
/// StringAttr. The Mojo parser wraps non-`TypedAttr` values (e.g. `ArrayAttr`)
/// in `#kgen.deferred` to satisfy PValue's typed-attribute contract; strip
/// those wrappers so the assembled dict exposes concrete attributes.
static ErrorTreeOr<DictionaryAttr> concretizeLLVMFnAttrArrays(Location loc,
                                                              ArrayAttr array) {
  mlir::AttrTypeReplacer stripDeferred;
  stripDeferred.addReplacement(
      [](DeferredAttr attr) -> std::pair<Attribute, WalkResult> {
        return {attr.getAttr(), WalkResult::advance()};
      });

  NamedAttrList llvmMetadata;
  DenseSet<StringAttr> seenMetadataNames;
  for (int i = 0, e = array.size(); i < e; i += 2) {
    auto name = dyn_cast<StringAttr>(array[i]);
    if (!name)
      return ErrorTree(loc, "cannot concretize name in 'llvm_metadata'");
    if (seenMetadataNames.contains(name)) {
      // NOTE: @llvm_metadata are processed and added in reverse order by the
      // parser.
      InFlightDiagnostic diag =
          mlir::emitWarning(loc, "duplicate LLVM metadata attribute for ")
          << name << ". Value of the last occurrence will be used.";
      continue;
    }
    seenMetadataNames.insert(name);
    llvmMetadata.append(name, stripDeferred.replace(array[i + 1]));
  }
  return llvmMetadata.getDictionary(array.getContext());
}

/// Unknown operations are allowed to use types and attributes with parameter
/// references. Substitute in concrete values for their references. Optionally
/// elaborate their locations.
static ElaborationState processGenericOp(ImplNode *parent, Operation *op) {
  // Scan all the attributes and types to look for uses of parameters.  We let
  // the walker scan the region hierarchy.
  SmallVector<NamedAttribute> newAttrs;
  bool changedAttrs = false;
  for (const NamedAttribute &namedAttr : op->getAttrs()) {
    Attribute value;
    HANDLE_EVALUATOR_CONC(value, parent, op->getLoc(), namedAttr.getValue());
    newAttrs.emplace_back(namedAttr.getName(), value);
    changedAttrs |= namedAttr.getValue() != newAttrs.back().getValue();
  }
  if (changedAttrs)
    op->setAttrs(newAttrs);

  if (auto func = dyn_cast<FuncOp>(op)) {
    if (auto fnAttrs =
            dyn_cast_or_null<ArrayAttr>(func->getAttr(kFnAttrsAttrName))) {
      ErrorTreeOr<DictionaryAttr> result =
          concretizeLLVMFnAttrArrays(op->getLoc(), fnAttrs);
      if (result.isError()) {
        parent->setToError(result.takeError());
        return ElaborationState::error();
      }
      func.setFnAttrsAttr(result.takeValue());
      func->removeAttr(kFnAttrsAttrName);
    }
    if (auto argAttrs =
            dyn_cast_or_null<ArrayAttr>(func->getAttr(kFnArgAttrsAttrName))) {
      SmallVector<Attribute> resultAttrs;
      for (Attribute perArgAttrArray : argAttrs) {
        ErrorTreeOr<DictionaryAttr> result = concretizeLLVMFnAttrArrays(
            op->getLoc(), cast<ArrayAttr>(perArgAttrArray));
        if (result.isError()) {
          parent->setToError(result.takeError());
          return ElaborationState::error();
        }
        resultAttrs.push_back(result.takeValue());
      }
      func.setFnArgAttrsAttr(ArrayAttr::get(op->getContext(), resultAttrs));
      func->removeAttr(kFnArgAttrsAttrName);
    }
  }

  // Check the types of results to find any parameters embedded in their
  // types.  We don't have to check operands because they are always checked
  // when being defined.
  for (OpResult result : op->getResults()) {
    Type type;
    HANDLE_EVALUATOR_CONC(type, parent, op->getLoc(), result.getType());
    result.setType(type);
  }

  // Scan the region list if present.  The walker will automatically recurse
  // for us, but we have to check the block arguments.
  for (Region &region : op->getRegions()) {
    for (Block &block : region) {
      for (Value arg : block.getArguments()) {
        Type type;
        HANDLE_EVALUATOR_CONC(type, parent, op->getLoc(), arg.getType());
        arg.setType(type);
      }
    }
  }

  // Post-rebind, a struct.gep into a flattened single-element register-passable
  // struct is an identity; fold it (as StructGEPOp::fold does) before the
  // verifier.
  if (auto gep = dyn_cast<StructGEPOp>(op)) {
    if (gep.getContainer().getType() == gep.getType()) {
      gep.replaceAllUsesWith(gep.getContainer());
      gep.erase();
      return ElaborationState::advance();
    }
  }

  return ElaborationState::advance();
}

//===----------------------------------------------------------------------===//
// collectOpsToProcess
//===----------------------------------------------------------------------===//

/// This simply walks the ParameterUseDefGraph and collects the list of ops that
/// need to be rewritten.
static void collectOpsToProcess(Region *scope, const ParameterUseDefGraph &uses,
                                std::vector<Operation *> &opsToRewrite) {
  // FIXME: The elaborator does not correctly handle the new parameter use-def
  // graph. Process the parameters in reverse: the same operation can define
  // multiple parameters, so punt those according to their most dominated
  // definition.
  opsToRewrite.reserve(opsToRewrite.size() + uses.params.size() +
                       uses.paramOps.size());
  llvm::SetVector<Operation *, SmallVector<Operation *, 8>,
                  SmallPtrSet<Operation *, 8>>
      defOps;
  for (StringAttr param : llvm::reverse(uses.params)) {
    auto it = uses.defs.find(param);
    assert(it != uses.defs.end());
    // Ignore the scope parent operation. Input parameters are set contextually.
    if (it->second.defOp == scope->getParentOp())
      continue;
    defOps.insert(it->second.defOp);
  }

  llvm::append_range(opsToRewrite, defOps.getArrayRef());
}

static void collectOpsToProcessInside(Region &toProcess, ImplNode *parent,
                                      std::vector<Operation *> &opsToRewrite) {
  auto &nestedScopes = parent->paramGraph.nestedScopes;
  auto it = nestedScopes.find(&toProcess);
  assert(it != nestedScopes.end());
  const ParameterUseDefGraph &uses = it->second;

  // Only process the ops in the branch that we ended up taking.
  for (Operation *paramOp : llvm::reverse(uses.paramOps)) {
    // Check if this op is in a region that is a child of the region we care
    // about. If not, don't process it.
    if (!toProcess.isAncestor(paramOp->getParentRegion()))
      continue;

    opsToRewrite.push_back(paramOp);
  }
  collectOpsToProcess(&toProcess, uses, opsToRewrite);
}

//===----------------------------------------------------------------------===//
// Elaborator Implementation
//===----------------------------------------------------------------------===//

Elaborator::Elaborator(SymbolTable &symtab,
                       ParameterCollector::Analysis &paramCache,
                       TargetInfoAttr target, const CompilationOptions &options,
                       ElaboratorCompileAsmFn compileAsmFn,
                       ElaboratorCompileOffloadFn compileOffloadFn,
                       const ElaborateGeneratorsOptions &config)
    : InterpreterCache(target, config.optimizeInterpreter), target(target),
      options(options), config(config), oldSymTab(symtab),
      env(symtab.getOp()->getAttrOfType<EnvAttr>(EnvAttr::getEnvAttrName())),
      cpuDevice(*loadContext(target.getContext())->get<AsyncRT::CPUDevice>()),
      g(this->cpuDevice),
      paramCache(paramCache, cpuDevice.getWorkQueue()->getParallelismLevel()),
      compileAsmFn(compileAsmFn), compileOffloadFn(compileOffloadFn) {}

//===----------------------------------------------------------------------===//
// Elaborator::finalizeInstance
//===----------------------------------------------------------------------===//

void Elaborator::finalizeInstance(ImplNode *node) {
  VerboseCompilerTimeTraceScope traceScope("finalizeInstance");
  // Erase everything but the entry blocks of each region.
  node->inst.walk<mlir::WalkOrder::PreOrder>([](Operation *op) {
    for (Region &region : op->getRegions())
      for (Block &block : llvm::make_early_inc_range(llvm::drop_begin(region)))
        block.erase();
  });
}

//===----------------------------------------------------------------------===//
// Elaborator::getConcreteFunction
//===----------------------------------------------------------------------===//

ErrorTreeOr<FuncOp>
Elaborator::getConcreteFunction(ImplNode *parent, Location loc,
                                FuncSymbolGenerator symbol) {
  StringAttr name = cast<FlatSymbolRefAttr>(symbol.getSymbol()).getAttr();
  auto gen = oldSymTab.lookup<GeneratorOpInterface>(name);
  // If this doesn't reference anything in the existing module, then it must
  // refer to a concrete function in the new module.
  if (!gen) {
    ErrorTreeOr<ImplNode *> found = lookupConcreteFunctionNode(loc, name);
    if (found.isError())
      return found.takeError();
    ImplNode *implNode = found.takeValue();
    // A generator instance is registered under its concrete name before it
    // has elaborated (or failed), so it must go through the same
    // readiness/error protocol as a call by generator name. Only an instance
    // with no expansion node is an already-concrete function.
    if (implNode->parent)
      return concretizeCallee(parent, implNode->parent, loc);
    return cast<FuncOp>(implNode->inst);
  }

  auto vals =
      ParameterExprArrayAttr::get(loc.getContext(), symbol.getParamValues());

  // Lookup the node if it already exists.
  ParamNode *node = getOrCreateNode(vals, gen, /*depth=*/0);
  return concretizeCallee(parent, node, loc);
}

ErrorTreeOr<FuncOp>
Elaborator::concretizeCallee(ImplNode *parent, ParamNode *node, Location loc) {
  // If the node has already been elaborated, just use that result.
  ElaborationState result =
      specializeGenerator(parent, node, loc, /*addWaiter=*/true);
  if (result.shouldSkipNode())
    return FuncOp();
  if (result.isError()) {
    // A failure not recorded on the node must still surface as an error,
    // never as an unfinished body.
    ErrorTreeOr<FuncOp> func = node->getFirstConcreteFunc();
    if (func.isError())
      return func;
    return ErrorTree(loc, "failed to elaborate callee function");
  }
  return node->getFirstConcreteFunc();
}

ErrorTreeOr<ImplNode *>
Elaborator::lookupConcreteFunctionNode(Location loc, StringAttr name) {
  ImplNode *implNode = concreteNodes.read([name](auto &insts) -> ImplNode * {
    auto iter = insts.find(name);
    return iter == insts.end() ? nullptr : iter->second;
  });
  if (!implNode)
    return ErrorTree(loc, "no concrete function for symbol '@" +
                              name.getValue().str() + "'");
  return implNode;
}

ErrorTree Elaborator::getMaxDepthError(ParamNode *node) {
  return ErrorTree(node->gen.getLoc(),
                   "elaborator expansion is " + Twine(config.maxDepth + 1) +
                       " levels deep - infinite recursion?");
}

//===----------------------------------------------------------------------===//
// Elaborator::getConcreteFunctionReference
//===----------------------------------------------------------------------===//

/// Wrap a concrete function lookup as a reference to the function, keeping its
/// error and its "not ready yet" result.
static ErrorTreeOr<FuncSymbolGenerator>
toFunctionReference(ErrorTreeOr<FuncOp> func) {
  if (func.isError())
    return func.takeError();
  if (!*func)
    return FuncSymbolGenerator();
  return FuncSymbolGenerator::get(func.takeValue());
}

void Elaborator::addNonblockingDependency(ImplNode *parent, Location loc,
                                          ParamNode *node) {
  assert(parent->numDependencies >= 1 && "impossible for impl to be done");
  parent->dependencies.emplace_back(loc, node);
  callInstantiationGraph.modify(
      [&](auto &map) { map[node][parent->parent].push_back(loc); });
  if (node->state.addWaiter()) {
    ++parent->numDependencies;
    node->andThenAsync([this, parent] { completeImplNodeProcessing(parent); });
  }
}

ErrorTreeOr<FuncSymbolGenerator>
Elaborator::getConcreteFunctionReference(ImplNode *parent, Location loc,
                                         FuncSymbolGenerator symbol) {
  StringAttr name = cast<FlatSymbolRefAttr>(symbol.getSymbol()).getAttr();
  ParamNode *node;
  if (auto gen = oldSymTab.lookup<GeneratorOpInterface>(name)) {
    // A function value can name a deeper instance of its own generator, as a
    // call can, so it is subject to the same depth limit.
    if (parent->parent->depth > config.maxDepth)
      return getMaxDepthError(parent->parent);
    auto vals =
        ParameterExprArrayAttr::get(loc.getContext(), symbol.getParamValues());
    node = getOrCreateNode(vals, gen, parent->parent->depth + 1);
  } else {
    // A concrete name refers to an instance that may still be elaborating,
    // unless it has no expansion node and is already a concrete function.
    ErrorTreeOr<ImplNode *> found = lookupConcreteFunctionNode(loc, name);
    if (found.isError())
      return found.takeError();
    ImplNode *implNode = found.takeValue();
    if (!implNode->parent)
      return FuncSymbolGenerator::get(cast<FuncOp>(implNode->inst));
    node = implNode->parent;
  }

  // Dispatch the elaboration but do not wait on it.
  ElaborationState result =
      specializeGenerator(parent, node, loc, /*addWaiter=*/false);
  if (result.shouldSkipNode()) {
    addNonblockingDependency(parent, loc, node);
    return FuncSymbolGenerator::getParamLess(
        FlatSymbolRefAttr::get(node->getMangledName()),
        symbol.getInstantiatedType(), {});
  }

  // The callee is already done. Report its failure as a call does, so the
  // error is the same whichever of the two finished first.
  ErrorTreeOr<ImplNode *> concrete = node->getFirstConcreteNode();
  if (concrete.isError())
    return getCallExpansionError(loc, node, concrete.takeError());
  if (result.isError())
    return ErrorTree(loc, "failed to elaborate callee function");
  return FuncSymbolGenerator::get(cast<FuncOp>(concrete.takeValue()->inst));
}

ErrorTreeOr<StructInstanceOp>
Elaborator::getConcreteStructTypeInstance(ImplNode *parent, Location loc,
                                          TypeInstanceRefAttr instref,
                                          bool addWaiter) {
  ImplNode *implNode = lookupImplNode(instref.getSymbol());
  assert(implNode && "the existence of an instance reference implies the "
                     "struct instance must have been created already");

  ElaborationState result =
      specializeGenerator(parent, implNode->parent, loc, addWaiter);
  if (result.shouldSkipNode())
    return StructInstanceOp();
  if (result.isError())
    return ErrorTree(loc, "failed to concretize struct type");
  return cast<StructInstanceOp>(implNode->inst);
}

ErrorTreeOr<TypeInstanceRefAttr>
Elaborator::getConcreteStructTypeReference(ImplNode *parent, Location loc,
                                           TypeGeneratorRefAttr genref) {
  StringAttr name = cast<FlatSymbolRefAttr>(genref.getSymbol()).getAttr();
  auto gen = oldSymTab.lookup<GeneratorOpInterface>(name);
  assert(gen && "expected a valid generator reference");
  // If this doesn't reference anything in the existing module, then it must
  // already refer to a concrete struct type in the new module.

  auto vals =
      ParameterExprArrayAttr::get(loc.getContext(), genref.getParamValues());
  ParamNode *calleeNode = getOrCreateNode(vals, gen, parent->parent->depth + 1);

  // Ensure elaboration is dispatched but return immediately. Track as an
  // eventual dependency.
  ElaborationState result =
      specializeGenerator(parent, calleeNode, loc, /*addWaiter=*/false);
  if (result.shouldSkipNode()) {
    // The callee node is not done yet, but we just need to track the dependency
    // and move on.
    addNonblockingDependency(parent, loc, calleeNode);
  } else if (result.isError()) {
    return ErrorTree(gen.getLoc(), "struct type instantiation failed");
  }

  return TypeInstanceRefAttr::get(
      SymbolRefAttr::get(loc->getContext(), calleeNode->getMangledName()),
      genref.getType());
}

ErrorTreeOr<Attribute>
Elaborator::concretizeSymbolsWithin(Attribute value, ImplNode *parent,
                                    Location loc, bool waitForFunctions) {
  mlir::AttrTypeReplacer replacer;
  std::optional<ErrorTree> error;
  replacer.addReplacement(
      [&](GeneratorAttr gen)
          -> std::optional<std::pair<Attribute, WalkResult>> {
        // Ignore parametric references and non-function generators.
        auto symbol = FuncSymbolGenerator::dynCast(gen);
        if (!symbol || !symbol.isFullyBound())
          return std::nullopt;
        ErrorTreeOr<FuncSymbolGenerator> ref =
            waitForFunctions
                ? toFunctionReference(getConcreteFunction(parent, loc, symbol))
                : getConcreteFunctionReference(parent, loc, symbol);
        if (ref.isError()) {
          error = ref.takeError();
          return std::make_pair(Attribute(gen), WalkResult::interrupt());
        }
        if (!*ref)
          return std::make_pair(Attribute(gen), WalkResult::interrupt());
        return std::make_pair(Attribute(ref.takeValue()), WalkResult::skip());
      });
  if (Attribute result = replacer.replace(value))
    return result;
  if (error)
    return std::move(*error);
  return Attribute();
}

//===----------------------------------------------------------------------===//
// Elaborator::addDeferredFunction
//===----------------------------------------------------------------------===//

void Elaborator::addDeferredFunction(OwningOpRef<FuncOp> func) {
  FuncOp op = func.release();
  StringAttr name = op.getSymNameAttr();

  concreteNodes.modify([&op, name, this](auto &map) {
    if (addConcreteFunc(op, name, map)) {
      deferredSymbols.push_back(op);
      addRegion(op.getBodyRegion());
    } else {
      op.erase();
    }
  });
}

//===----------------------------------------------------------------------===//
// Elaborator::processParamConstantOp
//===----------------------------------------------------------------------===//

template <typename OpT>
ElaborationState Elaborator::processParamConstantOp(ImplNode *parent, OpT op) {
  Attribute attr;
  HANDLE_EVALUATOR_CONC(attr, parent, op->getLoc(), op.getValue());
  auto value = cast<TypedAttr>(attr);

  // Root elaboration at the constant value and concretize any generator
  // references inside it. Multi-versioning is disallowed. The value only needs
  // the names of the functions it references, so do not wait on them. This
  // generator still completes only after they do, and interpreting it waits
  // for its completion.
  ErrorTreeOr<Attribute> concrete = concretizeSymbolsWithin(
      value, parent, op.getLoc(), /*waitForFunctions=*/false);
  if (concrete.isError()) {
    parent->setToError(concrete.takeError());
    return ElaborationState::error();
  }
  value = cast_or_null<TypedAttr>(concrete.takeValue());
  if (!value)
    return ElaborationState::skipNode();

  op.getResult().setType(value.getType());
  op.setValueAttr(value);
  return ElaborationState::advance();
}

//===----------------------------------------------------------------------===//
// Elaborator::instantiateGeneratorReference
//===----------------------------------------------------------------------===//

std::pair<ElaborationState, ImplNode *>
Elaborator::instantiateGeneratorReference(
    ImplNode *parent, Operation *user, FuncSymbolGenerator calleeSymbol,
    ParameterExprArrayAttr &inputParamKey, GeneratorOpInterface &gen,
    function_ref<bool(ParamNode *)> shouldWait) {
  // Lookup the callee.
  StringAttr name = cast<FlatSymbolRefAttr>(calleeSymbol.getSymbol()).getAttr();
  Operation *calleeOp = oldSymTab.lookup(name);

  ParamNode *calleeNode;
  if (!calleeOp || !isa<GeneratorOpInterface>(calleeOp)) {
    ImplNode *node =
        concreteNodes.read([name](auto &map) { return map.at(name); });

    // An instance is registered under its concrete name before its expansion
    // node has elaborated, so reaching it by that name must wait on the same
    // readiness protocol as a call by generator name; otherwise its body
    // reaches the interpreter with `kgen.param.*` ops still in it. An instance
    // without an expansion node is already concrete.
    if (!node->parent)
      return {ElaborationState::advance(), node};
    calleeNode = node->parent;
  } else {
    // Add in the mapping for parameters in the calls.
    inputParamKey = ParameterExprArrayAttr::get(user->getContext(),
                                                calleeSymbol.getParamValues());

    // If we already have a binding for this, we're done.
    gen = cast<GeneratorOpInterface>(calleeOp);

    // Check for excessive instantiation depth.
    if (parent->parent->depth > config.maxDepth) {
      parent->setToError(getMaxDepthError(parent->parent));
      return {ElaborationState::error(), nullptr};
    }

    // Find the tree node that corresponds to the thing we're calling.
    calleeNode = getOrCreateNode(inputParamKey, gen, parent->parent->depth + 1);
  }
  ElaborationState result = specializeGenerator(
      parent, calleeNode, user->getLoc(), shouldWait(calleeNode));
  if (result.shouldSkipNode())
    return {ElaborationState::skipNode(), nullptr};

  FailureOr<ImplNode *> concrete =
      collectConcreteImplementations(user->getLoc(), parent, calleeNode);
  if (failed(concrete))
    return {failure(), nullptr};
  return {ElaborationState(success()), *concrete};
}

//===----------------------------------------------------------------------===//
// Elaborator::collectConcreteImplementations
//===----------------------------------------------------------------------===//

FailureOr<ImplNode *>
Elaborator::collectConcreteImplementations(Location loc, ImplNode *parent,
                                           ParamNode *calleeNode) {
  // Get all valid implementations of the callee node.
  ErrorTreeOr<ImplNode *> concrete = calleeNode->getFirstConcreteNode();
  if (concrete.isError()) {
    parent->setToError(
        getCallExpansionError(loc, calleeNode, concrete.takeError()));
    return failure();
  }

  return concrete.takeValue();
}

ErrorTree Elaborator::getCallExpansionError(Location loc, ParamNode *calleeNode,
                                            ErrorTree cause) {
  std::string str = printSimpleParamAttrValues(calleeNode->gen.getInputParams(),
                                               calleeNode->inputParams,
                                               options.elaborationErrorVerbose);
  if (str.empty())
    return ErrorTree(loc, "call expansion failed", std::move(cause));
  return ErrorTree(
      loc, Twine("call expansion failed with parameter value(s): " + str),
      std::move(cause));
}

//===----------------------------------------------------------------------===//
// Elaborator::propagateSCCErrors
//===----------------------------------------------------------------------===//

void Elaborator::propagateSCCErrors(ArrayRef<ParamNode *> nodes) {
  // Check callees outside the SCC first so that the loop below sees their
  // errors. completeImplNodeProcessing has not checked them yet because it
  // waits for the whole SCC.
  for (ParamNode *node : nodes) {
    ImplNode *inode = &node->impl;
    while (!inode->recordedError() && !inode->dependencies.empty()) {
      auto [loc, genNode] = inode->dependencies.back();
      inode->dependencies.pop_back();
      if (failed(collectConcreteImplementations(loc, inode, genNode)))
        break;
    }
  }

  // An error can pass through several SCC nodes, so repeat until no new node
  // errors.
  for (bool changed = true; changed;) {
    changed = false;
    for (ParamNode *node : nodes) {
      ImplNode *inode = &node->impl;
      if (inode->recordedError())
        continue;
      for (auto [loc, genNode] : inode->sccRemovedDeps) {
        if (failed(collectConcreteImplementations(loc, inode, genNode))) {
          changed = true;
          break;
        }
      }
    }
  }

  for (ParamNode *node : nodes)
    node->impl.sccRemovedDeps.clear();
}

//===----------------------------------------------------------------------===//
// Elaborator::processGeneratorUser
//===----------------------------------------------------------------------===//

ElaborationState
Elaborator::processGeneratorUser(GeneratorUserOpInterface user,
                                 FuncSymbolGenerator calleeSymbol,
                                 ImplNode *parent) {
  // Not all operations can verify their callee type, if for instance, it is a
  // generic type. Verify here as a fallback.
  if (!calleeSymbol || !calleeSymbol.isFullyBound()) {
    parent->setToError(
        ErrorTree(user.getLoc(), "cannot reference parametric function"));
    return ElaborationState::error();
  }

  ParameterExprArrayAttr inputParamKey;
  GeneratorOpInterface gen;
  bool isBlocking = false;
  ParamNode *calleeNode;
  auto [result, concrete] = instantiateGeneratorReference(
      parent, user, calleeSymbol, inputParamKey, gen, [&](ParamNode *genNode) {
        calleeNode = genNode;
        return isBlocking = isa<ParamApplyOp>(user);
      });
  if (result.isError() || (result.shouldSkipNode() && isBlocking))
    return result;

  for (auto [i, resultType] : llvm::enumerate(user->getResultTypes())) {
    Type type;
    HANDLE_EVALUATOR_CONC(type, parent, user.getLoc(), resultType);
    user->getResult(i).setType(type);
  }

  StringAttr concreteSymName;
  if (result.shouldSkipNode()) {
    // The callee node is not done yet, but `isBlocking` is false, which means
    // we just need to track the dependency and move on.
    addNonblockingDependency(parent, user->getLoc(), calleeNode);
    concreteSymName = calleeNode->getMangledName();
  } else {
    // This resolved to a direct function call.
    FuncOp newCalleeFunc = dyn_cast<FuncOp>(*concrete->inst);
    assert(newCalleeFunc && "expected FuncOp as instantiated callee");

    // If this is a `kgen.param.apply`, bind its result here.
    if (auto apply = dyn_cast<ParamApplyOp>(*user))
      return processParamApplyOp(parent, apply, newCalleeFunc);
    concreteSymName = newCalleeFunc.getNameAttr();
  }

  // Regardless if the callee node is ready or not, we can concretize the callee
  // symbol reference immediately.
  IRRewriter b{OpBuilder(user)};
  auto newCallee =
      FuncSymbolGenerator::getParamLess(FlatSymbolRefAttr::get(concreteSymName),
                                        calleeSymbol.getInstantiatedType(), {});
  user.concretizeCallee(b, newCallee);
  return ElaborationState::advance();
}

//===----------------------------------------------------------------------===//
// Elaborator::processParamApplyOp
//===----------------------------------------------------------------------===//

/// Complete processing of a `kgen.param.apply` operation by invoking the
/// interpreter on the concrete callee and binding its result.
ElaborationState Elaborator::processParamApplyOp(ImplNode *inode,
                                                 ParamApplyOp op, FuncOp func) {
  // First concretize the operands.
  Attribute value;
  HANDLE_EVALUATOR_CONC(value, inode, op.getLoc(), op.getOperandsAttr());

  auto operandsAttr = cast<ParameterExprArrayAttr>(value);
  ErrorTreeOr<TypedAttr> result = interpretWithCache(
      op.getLoc(), func, operandsAttr,
      [this, inode, &op,
       func](ParameterExprArrayAttr &operands) -> ErrorTreeOr<TypedAttr> {
        ErrorTreeOr<Attribute> operandsOr =
            concretizeSymbolsWithin(operands, inode, op.getLoc());
        if (operandsOr.isError())
          return operandsOr.takeError();
        operands = cast_or_null<ParameterExprArrayAttr>(operandsOr.takeValue());
        if (!operands)
          return TypedAttr();
        inode->getEvaluator().setErrorLoc(op.getLoc());
        return inode->getEvaluator().evaluateFunction(func, operands);
      });
  if (result.isError()) {
    inode->setToError(result.takeError());
    return failure();
  }
  TypedAttr cached = result.takeValue();
  if (!cached)
    return ElaborationState::skipNode();

  // Bind the result and erase the operation.
  inode->getEvaluator().setDeclBinding(op.getParamDecl(), cached);
  op.erase();
  return ElaborationState::advance();
}

//===----------------------------------------------------------------------===//
// Elaborator::processCallOp
//===----------------------------------------------------------------------===//

/// Process a call_param op.
ElaborationState Elaborator::processCallOp(ImplNode *parent,
                                           GeneratorUserOpInterface call) {
  Attribute symbol;
  HANDLE_EVALUATOR_CONC(symbol, parent, call.getLoc(), call.getCallee());
  return processGeneratorUser(
      call, extractFuncSymbolGenerator(cast<TypedAttr>(symbol)), parent);
}

//===----------------------------------------------------------------------===//
// Locations and DebugInfo
//===----------------------------------------------------------------------===//

/// Concretizes the attribute that may contains parameters. If unsuccessful,
/// sets the ImplNode to the error state and returns null.
template <typename AttrType>
static AttrType concretizeAttr(AttrType attr, mlir::Location loc,
                               ImplNode *inode) {
  auto exprResult =
      inode->getEvaluator().concretizeParameterExpr(inode, loc, attr);
  if (exprResult.isError()) {
    inode->setToError(exprResult.takeError());
    return {};
  }
  // A debug attribute can name a generator this node never depended on, since
  // dependencies come from ops. The fold then yields null until that value
  // lands.
  if (LLVM_UNLIKELY(!*exprResult))
    return {};
  return cast<AttrType>(*exprResult);
}

/// Classify a fold that yielded null. Parking is safe because every null here
/// comes from `specializeGenerator`, which registers the continuation that
/// resumes the node. An unresolvable symbol errors at its source instead.
static ElaborationState pendingOrError(ImplNode *inode) {
  return inode->recordedError() ? ElaborationState::error()
                                : ElaborationState::skipNode();
}

/// Concretizes the location of an op or a block argument.
template <typename ArgOrOp>
static ElaborationState concretizeLocOf(ArgOrOp &argOrOp, ImplNode *inode) {
  LocationAttr loc = argOrOp.getLoc();
  if (LocationAttr newLocAttr = concretizeAttr<LocationAttr>(loc, loc, inode)) {
    argOrOp.setLoc(newLocAttr);
    return ElaborationState::advance();
  }
  return pendingOrError(inode);
}

static ElaborationState
concretizeLocsInScope(iterator_range<Block::iterator> scope, ImplNode *inode) {
  ElaborationState state = ElaborationState::advance();
  auto stop = [&](ElaborationState result) {
    state = result;
    return WalkResult::interrupt();
  };
  auto nullState = [&] { return pendingOrError(inode); };
  for (Operation &op : scope) {
    WalkResult walked = op.walk([&](Operation *op) {
      if (ElaborationState result = concretizeLocOf(*op, inode);
          result.isError() || result.shouldSkipNode())
        return stop(result);

      // Update the ValueInfo attr since they contain types.
      if (isa<DebugInfo::ValueOp, DebugInfo::KillOp>(op)) {
        DictionaryAttr attrs =
            concretizeAttr(op->getAttrDictionary(), op->getLoc(), inode);
        if (!attrs)
          return stop(nullState());
        op->setAttrs(attrs);
        return WalkResult::advance();
      }

      // To be defensive, we only concretize location attributes if we know
      // what we are dealing with.
      if (auto inlined = dyn_cast<DebugInfo::InlinedSubprogramScoped>(op)) {
        if (LocationAttr callLoc = inlined.getCallLocAttr()) {
          LocationAttr concrete =
              concretizeAttr<LocationAttr>(callLoc, op->getLoc(), inode);
          if (!concrete)
            return stop(nullState());
          inlined.setCallLocAttr(concrete);
        }
      }
      // When elaboration is complete, only the first block in any region is
      // valid (any other block may be illegal, e.g. due to how hlcf.comptime.if
      // is handled). So we only need to go through the region arguments.
      for (Region &r : op->getRegions()) {
        for (BlockArgument arg : r.getArguments())
          if (ElaborationState result = concretizeLocOf(arg, inode);
              result.isError() || result.shouldSkipNode())
            return stop(result);
      }

      // Walk over nested scopes.
      if (isa<DeclInterface>(op))
        return WalkResult::skip();

      return WalkResult::advance();
    });
    // Stop at the first interrupt: the node suspended, or the first failure is
    // the root cause and later ones report consequences.
    if (walked.wasInterrupted())
      return state;
  }
  return ElaborationState::advance();
}

/// Concretizes the locations of all operations within scope bound by the
/// specified block.
static ElaborationState concretizeLocsInScope(Block &scope, ImplNode *inode) {
  return concretizeLocsInScope({scope.begin(), scope.end()}, inode);
}

//===----------------------------------------------------------------------===//
// Elaborator::processComptimeIfOp
//===----------------------------------------------------------------------===//

/// We always erase this op and its nested scopes from the parameter graph -
/// it's been handled, and we don't want anyone else touching it later
/// considering we're about to delete the op itself.
static void recursivelyEraseFromNestedScopes(ImplNode *node, Operation *op) {
  ParameterUseDefGraph &paramGraph = node->paramGraph;

  // Compute the set of regions that live within `op` (including `op`'s own
  // regions). This is exactly { r : op->isAncestor(r->getParentOp()) }, the
  // predicate the old code tested against every scope in the graph — but
  // computed once in O(size of op's subtree).
  //
  // `ParameterUseDefGraph::calculate` flattens the graph so that the top-level
  // `nestedScopes` map holds the scopes for ALL nesting depths (see the comment
  // in `ParameterUseDefGraph::dump`: "Nested graphs are actually contained on
  // the top-level map"), and `copy` preserves that flattening when
  // `comptime.for` unrolling clones scopes. So every scope to erase is a key in
  // the top-level map, and erasing a key drops its whole sub-graph. We
  // therefore only need a direct, keyed erase against `regionsWithinOp` rather
  // than scanning every scope and walking each one's ancestor chain — the
  // latter was quadratic in the size of the enclosing function (every
  // comptime.if/comptime.for resolution rescanned the whole function's scope
  // graph).
  llvm::SmallPtrSet<Region *, 8> regionsWithinOp;
  for (Region &r : op->getRegions())
    regionsWithinOp.insert(&r);
  op->walk([&](Operation *o) {
    for (Region &r : o->getRegions())
      regionsWithinOp.insert(&r);
  });

  llvm::SmallPtrSet<Region *, 8> parentScopesToPrune;
  for (Region *r : regionsWithinOp) {
    paramGraph.nestedScopes.erase(r);
    if (Region *parent = r->getParentOp()->getParentRegion())
      parentScopesToPrune.insert(parent);
  }

  auto pruneNestedDecls = [&](ParameterUseDefGraph &g) {
    auto newEnd = llvm::remove_if(
        g.nestedDecls, [&](Region *r) { return regionsWithinOp.contains(r); });
    g.nestedDecls.erase(newEnd, g.nestedDecls.end());
  };
  pruneNestedDecls(paramGraph);
  for (Region *parentScope : parentScopesToPrune) {
    if (parentScope == paramGraph.scope)
      continue;
    auto it = paramGraph.nestedScopes.find(parentScope);
    if (it != paramGraph.nestedScopes.end())
      pruneNestedDecls(it->second);
  }
}

ElaborationState Elaborator::processComptimeIfOp(ImplNode *parent,
                                                 HLCF::ComptimeIfOp op) {
  // Select the live arm: first true condition's then, else the final else.
  size_t liveRegion = op.getNumRegions() - 1;
  for (auto [idx, attr] : llvm::enumerate(op.getCondAttrs())) {
    Attribute value;
    HANDLE_EVALUATOR_CONC(value, parent, op.getLoc(), cast<TypedAttr>(attr));
    if (cast<SIMDAttr>(value).getAsBool()) {
      liveRegion = idx;
      break;
    }
  }

  // Take the selected arm and simply inline those ops then elaborate them. We
  // can do this by splicing the op list into the parent block. We splice it
  // this way to avoid remapping the ops when we process them later.
  Region &toProcess = op->getRegion(liveRegion);

  // Push a new node and skip over the current frame until it completes.
  ImplNode::WorkItem item{{}, nullptr, parent->getEvaluator()};
  collectOpsToProcessInside(toProcess, parent, item.ops);

  // When the nested scope completes processing, finish processing the current
  // parameter if.
  item.onComplete = [liveRegion, debug = config.elaborateDebugInfo](
                        ImplNode *node) -> ElaborationState {
    assert(node->stack.size() >= 2 && "expected at least two work items");
    // Retrieve the current state.
    ImplNode::WorkItem &parentFrame = *std::next(node->stack.rbegin());
    auto op = cast<HLCF::ComptimeIfOp>(parentFrame.ops.back());

    // Splice the ops into the parent. Grab the terminator before the iterators
    // invalidate.
    Block::iterator iter = op->getIterator();
    Block &block = op->getRegion(liveRegion).front();

    // First update the locations if necessary
    if (debug) {
      if (ElaborationState result = concretizeLocsInScope(block, node);
          result.isError() || result.shouldSkipNode())
        return result;
    }

    Operation *terminator = block.getTerminator();
    op->getBlock()->getOperations().splice(iter, block.getOperations());
    Block *deadBlock = nullptr;

    // Update the values for the result parameters and do other processing
    // necessary for comptime.yield.
    if (auto yieldOp = dyn_cast<HLCF::ComptimeYieldOp>(terminator)) {
      // RAUW the op's results with the terminator's inputs.
      op->getResults().replaceAllUsesWith(yieldOp.getOperands());

      // Erase the terminator.
      terminator->erase();
    } else if (auto hlcfTerm =
                   dyn_cast<HLCF::ControlFlowTerminator>(terminator)) {
      // If it's an hlcf.return op, we have to split the block after the return.
      deadBlock = hlcfTerm->getBlock()->splitBlock(++hlcfTerm->getIterator());
      // Drop all uses of the if op because any of its uses will be null and
      // void at this point.
      op->dropAllDefinedValueUses();
    } else {
      node->setToError(ErrorTree(terminator->getLoc(),
                                 "unknown terminator kind for comptime if "
                                 "(compiler bug, please report!)"));
      return failure();
    }

    // The callback to the current frame finishes processing the current
    // operation, so take it off the parent frame's worklist.
    recursivelyEraseFromNestedScopes(node, op);
    op->erase();
    parentFrame.ops.pop_back();

    // Manually remove the ops in the dead block. Cannot drop everything
    // afterwards since it may contain ops from outer scopes.
    if (deadBlock) {
      llvm::erase_if(parentFrame.ops, [&](Operation *o) {
        return deadBlock->findAncestorOpInBlock(*o) != nullptr;
      });
    }
    return ElaborationState::advance();
  };

  parent->stack.push_back(std::move(item));
  return ElaborationState::skipFrame();
}

//===----------------------------------------------------------------------===//
// Elaborator::processComptimeForOp
//===----------------------------------------------------------------------===//

// Take a look at the HLCF::Loop operation generated by unrolling one iteration
// of a hlcf.comptime.for. If the loop is pointless, we can inline it into the
// containing region to reduce control flow complexity from downstream passes.
//
// This returns true if the rest of the containing logic is dead.
static bool simplifyParamForLoop(HLCF::LoopOp loop, HLCF::LoopOp outerLoop) {
  auto isBreakFrom = [&](Operation *op, HLCF::LoopOp l) {
    auto breakOp = dyn_cast<HLCF::BreakOp>(op);
    return breakOp && breakOp.getLabelAttr() == l.getLabelAttr();
  };

  Block &body = loop.getBodyBlock();

  // Simplify the loop.
  size_t numBreaks = 0;
  body.walk([&](Operation *op) {
    if (isBreakFrom(op, loop))
      ++numBreaks;
  });

  // If there are no breaks out of this loop, but we (nonetheless) end up with
  // a break from the outer loop, then we can inline the entire body of this
  // loop and break directly out of the outer loop.  This notably happens on the
  // final iteration, but can technically happen anywhere.
  if (numBreaks == 0 &&
      isBreakFrom(outerLoop.getBodyBlock().getTerminator(), outerLoop)) {
    // Change all the loop body argument values to be the initial values.
    for (auto [bbarg, value] :
         llvm::zip(body.getArguments(), loop.getOperands()))
      bbarg.replaceAllUsesWith(value);

    // Inline the loop into the containing region, including this break.
    loop->getBlock()->getOperations().splice(Block::iterator(loop),
                                             body.getOperations());
    // Remove the loop and anything after it, it is unreachable. Do this
    // bottom-up, so defs are removed before uses.
    auto &outerBody = outerLoop.getBodyBlock();
    while (1) {
      auto &op = outerBody.back();
      bool stop = &op == loop;
      op.erase();
      if (stop) // Stop when we remove the loop itself.
        break;
    }

    // Nothing in the original block should be scanned, we removed it.
    return true;
  }

  // If there is exactly one break from the HLCF loop and if it is the
  // terminator, then we know the loop is pointless - we can inline it into the
  // containing region.
  if (numBreaks != 1 || !isBreakFrom(body.getTerminator(), loop))
    return false;

  // Change all the loop body argument values to be the initial values.
  for (auto [bbarg, value] : llvm::zip(body.getArguments(), loop.getOperands()))
    bbarg.replaceAllUsesWith(value);

  // Replace any uses of the loop result with the final break operands.
  auto theBreak = cast<HLCF::BreakOp>(body.getTerminator());
  loop->replaceAllUsesWith(theBreak.getOperands());

  // Inline the loop into the containing region, dropping the break.
  body.getTerminator()->erase();
  loop->getBlock()->getOperations().splice(Block::iterator(loop),
                                           body.getOperations());
  // Remove the loop itself.
  loop.erase();
  return false;
}

ElaborationState Elaborator::processComptimeForOp(ImplNode *parent,
                                                  HLCF::ComptimeForOp op) {
  // First, concretize the iterator value and the hasnext/getnext expressions.
  Attribute initial, hasNext, getNextIter;
  HANDLE_EVALUATOR_CONC(initial, parent, op.getLoc(), op.getInitial());
  HANDLE_EVALUATOR_CONC(hasNext, parent, op.getLoc(), op.getHasNext());
  HANDLE_EVALUATOR_CONC(getNextIter, parent, op.getLoc(), op.getGetNextIter());

  // Get the result types of the for loop.  These are the values passed from
  // hlcf.comptime.for.break/continue across loop iterations and to the result
  // of the hlcf.comptime.for.  These are created by mem2reg promoting stack
  // objects in the body of the loop.
  SmallVector<Type> resultTypes;
  for (Type type : op.getResultTypes())
    HANDLE_EVALUATOR_CONC(resultTypes.emplace_back(), parent, op.getLoc(),
                          type);

  // Concretize the paramfor_has_next generator function.
  auto hasNextSymbol = extractFuncSymbolGenerator(cast<TypedAttr>(hasNext));
  if (!hasNextSymbol) {
    parent->setToError(ErrorTree(op.getLoc(),
                                 "INTERNAL ERROR: paramfor_has_next should "
                                 "resolve to a concrete function"));
    return failure();
  }
  ErrorTreeOr<FuncOp> hasNextFunc =
      getConcreteFunction(parent, op.getLoc(), hasNextSymbol);
  if (hasNextFunc.isError()) {
    parent->setToError(hasNextFunc.takeError());
    return failure();
  }
  if (!*hasNextFunc)
    return ElaborationState::skipNode();

  // Concretize the sequence generator function.
  auto getNextIterSymbol =
      extractFuncSymbolGenerator(cast<TypedAttr>(getNextIter));
  if (!getNextIterSymbol) {
    parent->setToError(
        ErrorTree(op.getLoc(), "INTERNAL ERROR: paramfor_get_next_iter should "
                               "resolve to a concrete function"));
    return failure();
  }
  ErrorTreeOr<FuncOp> getNextIterFunc =
      getConcreteFunction(parent, op.getLoc(), getNextIterSymbol);
  if (getNextIterFunc.isError()) {
    parent->setToError(getNextIterFunc.takeError());
    return failure();
  }
  if (!*getNextIterFunc)
    return ElaborationState::skipNode();

  // has_next should return a bool.
  FuncType hasNextType = FuncOp(*hasNextFunc).getFuncTypeGenerator().getBody();
  if (hasNextType.hasMemoryOnlyResult()) {
    parent->setToError(ErrorTree(
        op.getLoc(), "INTERNAL ERROR: paramfor_has_next should return a bool"));
    return failure();
  }
  // The generator should return a well-known struct.
  if (!FuncOp(*getNextIterFunc)
           .getFuncTypeGenerator()
           .getBody()
           .hasMemoryOnlyResult()) {
    parent->setToError(
        ErrorTree(op.getLoc(),
                  "INTERNAL ERROR: iterator should have memory-only result"));
    return failure();
  }

  // Generate the series of values.
  auto iterator = cast<TypedAttr>(initial);

  SmallVector<TypedAttr> values;
  int64_t loopUnrollCount = 0;

  while (true) {
    // We will unroll the loop N+1 times, because we have to run the body on the
    // final iterator value.
    values.push_back(iterator);
    assert(iterator.getType() == cast<TypedAttr>(initial).getType() &&
           "each iterator value should match the initial value");

    // Check to see if we are supposed to stop here.
    parent->getEvaluator().setErrorLoc(op.getLoc());

    // Check if the iterator is a memory-only type, then hasNextFunc will take
    // a pointer input.
    TypedAttr hasNextInput = iterator;
    if (hasAddress(hasNextType.getArgConvention(0)))
      hasNextInput =
          StoreToMemAttr::get(iterator, hasNextType.getArguments()[0]);

    // Iterator states recur across instantiations of the enclosing generator.
    auto hasNextKey =
        ParameterExprArrayAttr::get(op.getContext(), {hasNextInput});
    ErrorTreeOr<TypedAttr> hasNextResult = interpretWithCache(
        op.getLoc(), *hasNextFunc, hasNextKey,
        [parent, &hasNextFunc,
         &hasNextInput](ParameterExprArrayAttr &) -> ErrorTreeOr<TypedAttr> {
          return parent->getEvaluator().evaluateFunction(*hasNextFunc,
                                                         hasNextInput);
        });
    if (hasNextResult.isError()) {
      parent->setToError(hasNextResult.takeError());
      return failure();
    }
    if (!cast<SIMDAttr>(hasNextResult.takeValue()).getAsBool())
      break;

    // Get the next iterator value.
    iterator =
        StoreToMemAttr::get(iterator, PointerType::get(iterator.getType()));
    parent->getEvaluator().setErrorLoc(op.getLoc());
    auto nextKey = ParameterExprArrayAttr::get(op.getContext(), {iterator});
    ErrorTreeOr<TypedAttr> nextResult = interpretWithCache(
        op.getLoc(), *getNextIterFunc, nextKey,
        [parent, &getNextIterFunc,
         &iterator](ParameterExprArrayAttr &) -> ErrorTreeOr<TypedAttr> {
          return parent->getEvaluator().evaluateFunctionWithResultSlot(
              *getNextIterFunc, iterator);
        });
    if (nextResult.isError()) {
      parent->setToError(nextResult.takeError());
      return failure();
    }
    iterator = nextResult.takeValue();
    ++loopUnrollCount;
  }

  if (config.loopUnrollingWarnThreshold > 0 &&
      loopUnrollCount > config.loopUnrollingWarnThreshold) {
    InFlightDiagnostic diag = mlir::emitWarning(
        op->getLoc(), "comptime for unrolling loop more than " +
                          Twine(config.loopUnrollingWarnThreshold) +
                          " times may cause long "
                          "compilation time and large code size. (use "
                          "'--loop-unrolling-warn-threshold' to increase the "
                          "threshold or set to `0` to disable this warning)");
  }

  // Measured here because unrolling clones the body before the completion
  // runs.
  std::optional<ComptimeForRecord> record;
  if (config.printStats) {
    record = ComptimeForRecord{
        op.getLoc(),
        StringAttr::get(op.getContext(), parent->parent->gen.getName()),
        loopUnrollCount, countOps(op.getBody()), /*resultOps=*/0};
  }

  // The else body should be unreachable after LowerSemanticCF.
  assert(isa<HLCF::UnreachableOp>(op.getElseRegion().front().front()) &&
         "LowerSemanticCF didn't lower the else block of comptime.for?");

  // Lower the `hlcf.comptime.for` into an outer loop and wrapper loops for each
  // generated iteration. This way, we can lower `continue` to a break to the
  // wrapper loop to model exiting a single iteration and lower `break` to a
  // break to the outer loop to model exiting the whole loop.
  IRRewriter b{OpBuilder(op)};
  StringAttr outerLabel = b.getStringAttr("param_for_outer");
  auto outerLoop =
      HLCF::LoopOp::create(b, op.getLoc(), resultTypes, outerLabel);
  b.createBlock(&outerLoop.getBody());

  // Now generate the loop bodies and set up their elaboration at the same time.
  // Start by taking the current op off the worklist. It will be deleted by the
  // end of this function.
  parent->stack.back().ops.pop_back();

  // Add a worklist item to delete the comptime.for op when all the iterations
  // are processed and done and cleanup the result IR.
  ImplNode::WorkItem finalItem{{}, nullptr, parent->getEvaluator()};
  finalItem.onComplete = [this, op, parent, outerLoop,
                          record](ImplNode *node) mutable -> ElaborationState {
    // Remove the original hlcf.comptime.for now that it has been lowered.
    recursivelyEraseFromNestedScopes(parent, op);
    op.erase();

    // Simplify each of the hlcf.loop ops in the result.
    for (auto loop : llvm::make_early_inc_range(
             outerLoop.getBody().getOps<HLCF::LoopOp>())) {
      if (simplifyParamForLoop(loop, outerLoop))
        break;
    }

    // Count before the outer loop is simplified, which may splice its body
    // into the parent and erase it.
    if (record) {
      record->resultOps = countOps(outerLoop.getBody());
      comptimeForStats.modify(
          [&](auto &records) { records.push_back(*record); });
    }

    // Check to see if we can simplify the final outer loop.
    simplifyParamForLoop(outerLoop, outerLoop);

    // Each iteration of the hlcf.comptime.for will be turned into a nested
    // hlcf.loop and many of them will be trivial (no breaks/continues out of
    // them other than the final one).  Clean up the IR to improve compile time.
    return ElaborationState::advance();
  };
  parent->stack.push_back(std::move(finalItem));

  // Upon completion of elaboration of each such generated loop, replace the
  // `hlcf.comptime.for` terminators with the appropriate HLCF ones.
  auto makeCompletion =
      [debug = config.elaborateDebugInfo, outerLabel](
          Region &region) -> std::function<ElaborationState(ImplNode *)> {
    return [debug, &region, outerLabel](ImplNode *node) -> ElaborationState {
      if (debug) {
        if (ElaborationState result =
                concretizeLocsInScope(region.front(), node);
            result.isError() || result.shouldSkipNode())
          return result;
      }

      auto thisLoop = cast<HLCF::LoopOp>(region.getParentOp());

      // Replace the `hlcf.comptime.for` terminators with runtime variants.
      region.walk([&](Operation *op) {
        if (isa<HLCF::ComptimeForOp>(op))
          return WalkResult::skip();
        if (isa<HLCF::ComptimeForBreakOp>(op)) {
          IRRewriter b{OpBuilder(op)};
          b.replaceOpWithNewOp<HLCF::BreakOp>(op, op->getOperands(),
                                              outerLabel);
          return WalkResult::advance();
        }
        if (isa<HLCF::ComptimeForContinueOp>(op)) {
          IRRewriter b{OpBuilder(op)};
          b.replaceOpWithNewOp<HLCF::BreakOp>(op, op->getOperands(),
                                              thisLoop.getLabelAttr());
          return WalkResult::advance();
        }
        return WalkResult::advance();
      });

      return ElaborationState::advance();
    };
  };

  // Compute the ops that need to be processed in the body.
  std::vector<Operation *> opsToRewrite;
  collectOpsToProcessInside(op.getBody(), parent, opsToRewrite);
  ParamDeclAttr iterParamDecl = op.getParamDecl();

  auto replaceArgs = [](Region &body, ValueRange argValues) {
    // Replace the arguments with the results of the previous loop. Then erase
    // the arguments.
    for (auto [arg, res] : llvm::zip(body.getArguments(), argValues))
      arg.replaceAllUsesWith(res);
    body.front().eraseArguments(0, body.getNumArguments());
  };

  // Finally, stamp out all of the iterations into a HLCF loop for each.
  IRMapping mapping;
  auto &nestedScopes = parent->paramGraph.nestedScopes;
  SmallVector<DeclInterface> nestedDecls;
  op.getBody().walk([&](DeclInterface decl) { nestedDecls.push_back(decl); });
  IREvaluator evaluator = parent->getEvaluator();

  // Forward the result of one iteration into the next.
  ValueRange nextOperands = op.getOperands();
  for (TypedAttr value : values) {
    // Create the loop op for this iteration and clone the body into it.
    auto loop = HLCF::LoopOp::create(b, op.getLoc(), resultTypes);
    mapping.clear();
    op.getBody().cloneInto(&loop.getBody(), mapping);
    replaceArgs(loop.getBody(), nextOperands);
    nextOperands = loop.getResults();

    // Map the ops to rewrite from the original body into the clone one.
    ImplNode::WorkItem nextItem{{}, makeCompletion(loop.getBody()), evaluator};

    for (Operation *op : opsToRewrite)
      nextItem.ops.push_back(mapping.lookup(op));

    // If any DeclInterface got cloned, we also have to make sure to clone its
    // parameter use-def list.
    for (DeclInterface nestedDecl : nestedDecls) {
      Operation *cloned = mapping.lookup(nestedDecl);
      for (auto [declRegion, clonedRegion] :
           llvm::zip(nestedDecl->getRegions(), cloned->getRegions()))
        nestedScopes.try_emplace(&clonedRegion,
                                 nestedScopes.at(&declRegion).copy(mapping));
    }

    // Now schedule the work item for this body, binding this iterator value
    // to the loop decl parameter. Concretize the decl's type through the
    // current parameter bindings before comparing: the raw decl type can
    // carry parametric references (e.g. pack expansions, or
    // `#kgen.param_list.tabulate` inside `Tuple<...>`) that reduce to the
    // concretized form the iterator values carry only after substitution.
    Type concreteIterType;
    HANDLE_EVALUATOR_CONC(concreteIterType, parent, op.getLoc(),
                          iterParamDecl.getType());
    assert(concreteIterType == value.getType() &&
           "iterator value type should match the loop decl type");
    nextItem.evaluator.setDeclBinding(iterParamDecl, value);
    parent->stack.push_back(std::move(nextItem));
  }

  HLCF::BreakOp::create(b, op.getLoc(), nextOperands, outerLabel);
  op.replaceAllUsesWith(outerLoop.getResults());
  return ElaborationState::skipFrame();
}

//===----------------------------------------------------------------------===//
// Elaborator::processScope
//===----------------------------------------------------------------------===//

void Elaborator::completeImplNodeProcessing(ImplNode *inode) {
  ParamNode *p = inode->parent;
  // This waiter was triggered in an error scenario. No further action is needed
  // because we are destroying the tree.
  if (p->getIsError())
    return;
  // If the node resulted in an error or all outstanding dependencies are
  // done, complete node processing. Otherwise, if the node has an error state,
  // it could end up completing early. Avoid double-completion by using a flag.
  //
  // NOTE: This is one of the two spots where an ImplNode may be accessed in
  // parallel. Synchronize the error state check using an atomic. Any data race
  // here is benign but this makes TSAN happy.
  bool hasError = inode->recordedError();
  if ((!hasError && (--inode->numDependencies != 0)) ||
      inode->done.exchange(true)) {
    signalWorklist();
    return;
  }

  if (!hasError) {
    // If this node is part of an SCC, we need to wait for the chain to
    // complete. We know we're the only thread in here due to the atomic. When
    // we reset `done` to false, it's possible an error state will cause another
    // thread to enter, but that should be okay.
    if (inode->sccCh) {
      inode->numDependencies = 1;
      inode->done = false;
      std::move(inode->sccCh).emplace();
      return;
    }

    // Complete processing of outstanding dependencies. Process in reverse with
    // `pop_back` so that forks will end up in the same state.
    while (!inode->dependencies.empty()) {
      auto [loc, genNode] = inode->dependencies.back();
      inode->dependencies.pop_back();

      // Check for errors in dependencies.
      FailureOr<ImplNode *> concrete =
          collectConcreteImplementations(loc, inode, genNode);
      if (failed(concrete))
        break;
    }

    if (!inode->recordedError())
      finalizeInstance(inode);
  }

  // If this is the last implementation node for its parent parameter node to
  // complete, then the parameter node is done.
  g.numWorkItems.fetch_add(p->state.markDone());
  p->emplace();
  signalWorklist();
}

void Elaborator::processImplNodeTask(ImplNode *inode) {
  // Process the node. If processing the node got pre-empted, then return. It
  // will get scheduled again later.
  // If processImplNode returns success, it means the node is either fully
  // processed or in error state, no more to do here so we can complete it.
  // Otherwise, it means the node is being suspended and will be resumed later
  // once its blocker is done.
  if (succeeded(processImplNode(inode))) {
    // Only increment numWorkItems if inode is not in error state because we
    // don't put an errored-out node's dependencies back onto the worklist. This
    // also means the worklist does not keep track of error nodes. If we put it
    // onto the worklist and signal the worklist below, this can cause
    // numWorkItems become 0 multiple times and lead to g.worklistCh to be
    // emplaced multiple times which is illegal.
    if (!inode->parent->getIsError())
      g.numWorkItems.fetch_add(1);
    completeImplNodeProcessing(inode);
    flushInterpreterCalls();
  }
  // Signal the worklist that the work is complete.
  if (!inode->parent->getIsError())
    signalWorklist();
}

void Elaborator::scheduleImplNode(ImplNode *inode) {
  cpuDevice.getWorkQueue()->addTask(
      [inode, this] { processImplNodeTask(inode); });
}

LogicalResult Elaborator::processImplNode(ImplNode *inode) {
  // Check for a root node.
  if (!inode->inst) {
    // Begin specialization of the parameter node. Immediately suspend
    // execution by returning `failure`.
    (void)specializeGenerator(inode, inode->parent, inode->parent->gen.getLoc(),
                              /*addWaiter=*/true);
    return failure();
  }
  if (inode->stack.empty())
    return success();

  VerboseCompilerTimeTraceScope traceScope(
      "processImplNode", [inode] { return inode->inst.getName().str(); });

  while (!inode->stack.empty()) {
    ImplNode::WorkItem &item = inode->stack.back();
    [[maybe_unused]] size_t size = inode->stack.size();
    ElaborationState result = processScope(inode, item);
    if (result.isError()) {
      // Interrupt indicates a fatal error.
      assert(inode->recordedError() &&
             "node processing interrupted but no error set");
      return success();
    }
    if (result.shouldSkipFrame()) {
      // Skip indicates we need to move to another frame first.
      assert(inode->stack.size() > size && "skip with no new frame");
      continue;
    }
    if (result.shouldSkipNode()) {
      // Node skip indicates to suspend elaboration of the current function
      // and come back later.
      return failure();
    }
    // Advance indicates the current work item's operation list was exhausted.
    assert(inode->stack.size() == size && "new frame with no skip");
    assert(item.ops.empty() && "advance did not exhaust worklist");
    if (item.onComplete) {
      ElaborationState result = item.onComplete(inode);
      // Keep the frame so the resume runs the callback again.
      if (result.shouldSkipNode())
        return failure();
      if (result.isError()) {
        assert(inode->recordedError() && "callback failed but no error set");
        return success();
      }
    }
    inode->stack.pop_back();
  }
  assert(!inode->recordedError() && "unexpected error");
  return success();
}

ElaborationState Elaborator::processScope(ImplNode *node,
                                          ImplNode::WorkItem &item) {
  VerboseCompilerTimeTraceScope traceScope("processScope", [&item]() {
    return std::to_string(item.ops.size()) + " ops";
  });

  // Processing an op may generate more stuff, or even delete the op being
  // processed.
  while (!item.ops.empty()) {
    Operation *op = item.ops.back();
    ElaborationState result = processOp(node, op);
    if (result.isError() || result.shouldSkipFrame() || result.shouldSkipNode())
      return result;
    item.ops.pop_back();
  }
  return ElaborationState::advance();
}

ElaborationState Elaborator::processOp(ImplNode *node, Operation *op) {
  if (auto declare = dyn_cast<ParamDeclareOp>(op))
    return processParamDeclareOp(node, declare);
  if (auto constant = dyn_cast<ParamConstantOp>(op))
    return processParamConstantOp(node, constant);
  if (auto constant = dyn_cast<ParamMaterializeOp>(op))
    return processParamConstantOp(node, constant);
  if (auto rebindOp = dyn_cast<RebindOp>(op))
    return processRebindOp(node, rebindOp);
  if (auto assertOp = dyn_cast<ParamAssertOp>(op))
    return processParamAssertOp(node, assertOp);
  if (auto ifOp = dyn_cast<HLCF::ComptimeIfOp>(op))
    return processComptimeIfOp(node, ifOp);
  if (auto forOp = dyn_cast<HLCF::ComptimeForOp>(op))
    return processComptimeForOp(node, forOp);
  if (auto call = dyn_cast<GeneratorUserOpInterface>(op))
    return processCallOp(node, call);
  if (auto compileOffload = dyn_cast<CompileOffloadOp>(op))
    return processCompileOffload(node, compileOffload);
  if (auto deferred = dyn_cast<DeferredOp>(op))
    return processDeferredOp(node, deferred);

  // Delay elaboration of the DILocalVariableAttr until when locations are
  // elaborated.
  if (isa<DebugInfo::ValueOp, DebugInfo::KillOp>(op))
    return ElaborationState::advance();

  // NOTE: We only need to elaborate locations manually for generic ops if we
  // don't do it globally.
  return processGenericOp(node, op);
}

//===----------------------------------------------------------------------===//
// Elaborator::specializeGenerator
//===----------------------------------------------------------------------===//

ParamNode *Elaborator::getOrCreateNode(ParameterExprArrayAttr values,
                                       GeneratorOpInterface gen, size_t depth) {
  // Most calls name a node that already exists, so look it up under the reader
  // lock and take the writer lock only to create one. `SmartRWMutex` cannot be
  // upgraded, so the writer lock repeats the lookup: another thread can insert
  // this key while no lock is held, and `specializeGenerator` elects the thread
  // that elaborates a node by test-and-set on the node itself, which requires
  // exactly one node per key.
  std::pair<ParameterExprArrayAttr, GeneratorOpInterface> key(values, gen);
  ParamNode *paramNode = g.nodes.read([&key](const auto &map) -> ParamNode * {
    if (auto it = map.find(key); it != map.end())
      return it->second.get();
    return nullptr;
  });
  if (!paramNode) {
    paramNode = g.nodes.modify([&](auto &map) {
      std::unique_ptr<ParamNode> &n = map[key];
      if (!n)
        n = std::make_unique<ParamNode>(cpuDevice, gen, values, depth, &g);
      return n.get();
    });
  }
  // Add the node to the concrete nodes map regardless of whether it was
  // created or not. This guarantees that both nodes (ParamNode and ImplNode)
  // are in the corresponding maps (g.nodes and concreteNodes) when this
  // function returns.
  StringAttr name = paramNode->getMangledName();
  ImplNode *implNode = &paramNode->impl;
  bool isConcrete = concreteNodes.read(
      [name](const auto &map) { return map.contains(name); });
  if (!isConcrete) {
    concreteNodes.modify(
        [name, implNode](auto &map) { map.try_emplace(name, implNode); });
  }
  return paramNode;
}

ElaborationState Elaborator::specializeGenerator(ImplNode *inode,
                                                 ParamNode *genNode,
                                                 Location from,
                                                 bool addWaiter) {
  switch (genNode->state.markInProgress()) {
  case ParamNodeState::DONE:
    if (genNode->getIsError())
      return ElaborationState::error();

    return ElaborationState::advance();

  case ParamNodeState::IN_PROGRESS:
    // If the worker hit a parameter node that is already in progress, this
    // could mean two things:
    //
    // 1. The parameter node is being handled by another worker.
    // 2. A generator recursively calls into the same instantiation of itself.
    //
    // The first case is impossible in single-threaded, DFS traversal of the
    // expansion graph, because the elaborator will process generator
    // instantiations as soon as they are encountered.
    //
    // In that situation, the elaborator assumes the recursive generator
    // instantiation will have at most one successful candidate. This is valid
    // because:
    //
    // 1. If there is more than one, the total number of candidates is infinity
    //    due to recursion.
    // 2. If there are zero successful candidates, then elaboration of the rest
    //    of the function will fail anyways, and the error will be propagated
    //    up.
    //
    // However, the elaborator does not know will candidate will succeed, so it
    // must defer the processing of the recursive call to the end of the
    // worklist. The elaborator also places the restriction that recursive calls
    // cannot have result parameters. Although the following is well-formed:
    //
    // ```mlir
    // kgen.generator @foo<() -> x>() {
    //   kgen.call @foo<() -> y>()
    //   %0 = kgen.param.constant = <y>
    //   kgen.param.result_bind<2>
    //   hlcf.return
    // }
    // ```
    //
    // It will be rejected as forbidden, because analyzing which operations to
    // defer would be too complex, and it could result in recursively deferring
    // operations if, for example, another recursive call would depend on `y`.
    //
    // In multi-threaded execution, call resolution is also deferred as late as
    // possible. This maximizes parallelism on the expansion graph (without
    // intra-node parallelism) while correctly handling recursion.
    if (addWaiter && !inode->blocker.has_value()) {
      if (genNode->state.addWaiter()) {
        inode->blocker = std::make_pair(from, genNode);
        genNode->andThenAsync([inode, this] {
          inode->blocker.reset();
          processImplNodeTask(inode);
        });
        return ElaborationState::skipNode();
      }
      // Raced with node completion.
      return ElaborationState::advance();
    }
    return ElaborationState::skipNode();
  default:
    break;
  }

  GeneratorOpInterface gen = genNode->gen;

  ArrayRef<TypedAttr> inputParamValues = genNode->inputParams.getValue();
  ArrayRef<ParamDeclAttr> inputParamDecls = gen.getInputParams();

  VerboseCompilerTimeTraceScope traceScope(
      "specializeGenerator", [name = gen.getName()] { return name.str(); });

  // TODO (low prio): Some day we could mangle "instantiated from here"
  // information into the location.
  OpBuilder b(gen.getContext());
  StringAttr mangledName = genNode->getMangledName();

  // Whether the body of the generator needs to be instantiated too. If false,
  // regions of the generator will not be carried over to the specialized
  // instance.
  bool instantiateBody;
  InstantiatedOpInterface instance;
  if (auto generatorOp = dyn_cast<GeneratorOp>(*gen)) {
    instance = cast<InstantiatedOpInterface>(*FuncOp::create(
        b, gen.getLoc(), mangledName,
        FuncType::get(
            generatorOp.getFunctionType(),
            generatorOp.getFuncTypeGenerator().getBody().getArgConventions(),
            generatorOp.getFuncTypeGenerator().getBody().getFnEffects()),
        inlineLevelOrAutomatic(generatorOp.getInlineLevel()),
        generatorOp.getExportKind(), generatorOp.getExternal(),
        /*convergent=*/false, generatorOp.getLinkageNameAttr(),
        generatorOp.getDecorators(), DictionaryAttr::get(b.getContext())));
    cast<FuncOp>(*instance).setInlineLevelAttr(
        generatorOp.getInlineLevelAttr());
    auto newFunc = cast<FuncOp>(*instance);
    if (!generatorOp.getFnAttrs().empty())
      newFunc->setAttr(kFnAttrsAttrName, generatorOp.getFnAttrs());
    if (!generatorOp.getFnArgAttrs().empty())
      newFunc->setAttr(kFnArgAttrsAttrName, generatorOp.getFnArgAttrs());
    // The instance is created with an empty discardable dictionary; forward
    // the offload target-attribute dictionary so the target backend can read
    // it off the compiled kernel function.
    if (auto targetAttrs = generatorOp->getDiscardableAttr(
            CompileOffloadOp::getTargetAttrsForwardedAttrName())) {
      newFunc->setAttr(CompileOffloadOp::getTargetAttrsForwardedAttrName(),
                       targetAttrs);
    }
    instantiateBody = true;
  } else {
    auto structGenOp = dyn_cast<StructGeneratorOp>(*gen);
    instance = cast<InstantiatedOpInterface>(*StructInstanceOp::create(
        b, gen.getLoc(), mangledName, /*sym_visibility=*/nullptr,
        structGenOp.getValueDomainType(), structGenOp.getMetaType()));
    instantiateBody = false;
  }

  ParameterUseDefGraph childGraph(instance.getBodyRegion());
  std::vector<Operation *> opsToRewrite;
  if (instantiateBody) {
    // Get a partial ordering of parameter definitions and uses that are listed
    // "top down" in our evaluation order, if we don't have one already. This
    // should happen exactly once for each  node. This will be tricky to
    // parallelize as-is - we should change the approach a bit to have a
    // ParametricNode (or similar) that doesn't store the input parameters, in
    // which we could store the ParameterUseDefGraph.

    // Most generators already have a graph, so look it up under the reader lock
    // and take the writer lock only to compute a missing one.
    ParameterUseDefGraph *genNodeGraph =
        knownGraphs.read([gen](const auto &map) -> ParameterUseDefGraph * {
          if (auto it = map.find(gen); it != map.end())
            return it->second.get();
          return nullptr;
        });
    if (!genNodeGraph) {
      genNodeGraph = knownGraphs.modify([&gen, this](auto &map) mutable {
        // Repeat the lookup: another thread can insert this generator while no
        // lock is held.
        if (auto it = map.find(gen); it != map.end())
          return it->second.get();

        auto newGraph =
            std::make_unique<ParameterUseDefGraph>(gen.getBodyRegion());

        // calculate() modifies gen.getBodyRegion(), so this needs to be done
        // in a thread safe manner to avoid tsan failures.
        newGraph->calculate(paramCache.getThreadLocalCache());

        return map.try_emplace(gen, std::move(newGraph)).first->second.get();
      });
    }

    // Clone the body of the generator into the function.
    // TODO: is there a nice way for us to avoid cloning this?
    IRMapping map;
    gen.getBodyRegion().cloneInto(&instance.getBodyRegion(), map);

    // Map from the generator to the new function for the parameter graph copy.
    map.map(gen.getOperation(), instance.getOperation());
    // Copy over the parameter use-def graph for this clone.
    childGraph = genNodeGraph->copy(map);

    // Collect the operations to rewrite from this function.
    llvm::append_range(opsToRewrite, llvm::reverse(childGraph.paramOps));
    opsToRewrite.push_back(instance);
    collectOpsToProcess(&instance.getBodyRegion(), childGraph, opsToRewrite);
  } else {
    // If body instantiation is not needed, the childGraph should just contain
    // the instance op itself as the only op to process.
    instance.getBodyRegion().push_back(new Block());
    childGraph.paramOps.push_back(instance);
    opsToRewrite.push_back(instance);
  }

  addRegion(instance.getBodyRegion());

  ImplNode *newFuncNode = &genNode->impl;
  newFuncNode->initialize(instance, std::move(childGraph));

  // Since the symbol will have a new name, we need to update the linkage name
  // in the subprogram information (if any).
  if (auto newFunc = dyn_cast<FuncOp>(*instance)) {
    if (auto scope = newFunc.getSubprogramScope()) {
      SmallVector<StringAttr> paramValues;
      for (TypedAttr value : inputParamValues) {
        std::string result;
        llvm::raw_string_ostream os(result);
        prettyPrintParameter(value, os);
        paramValues.push_back(b.getStringAttr(result));
      }
      DebugInfo::SourceNameAttr sourceName = scope.getSourceName();
      sourceName = DebugInfo::SourceNameAttr::get(
          sourceName.getName(), sourceName.getParamTypes(),
          sourceName.getArgTypes(), paramValues, sourceName.getParent(),
          sourceName.getKind(), sourceName.getDecorators());
      StringRef linkageName = newFunc.getSymName();
      if (inputParamValues.empty())
        linkageName.consume_back("_concrete");
      DebugInfo::updateSubprogram(newFunc, b.getStringAttr(linkageName),
                                  sourceName);
    }
  }

  std::function<ElaborationState(ImplNode *)> onComplete;
  if (config.elaborateDebugInfo) {
    // We need to recursively elaborate locations within nested regions, both on
    // ops and block arguments. We do this after the worklist is processed, to
    // ensure that all parameter computation is completed, e.g. we have
    // processed all kgen.param.decl ops.
    onComplete = [](ImplNode *inode) -> ElaborationState {
      if (ElaborationState result = concretizeLocOf(*inode->inst, inode);
          result.isError() || result.shouldSkipNode())
        return result;
      return concretizeLocsInScope(inode->inst.getBodyRegion().front(), inode);
    };
  }

  IREvaluator evaluator(*this, newFuncNode);
  for (auto [decl, val] : llvm::zip(inputParamDecls, inputParamValues))
    evaluator.setDeclBinding(decl, val);

  ImplNode::WorkItem item{std::move(opsToRewrite), std::move(onComplete),
                          std::move(evaluator)};
  newFuncNode->stack.push_back(std::move(item));

  if (addWaiter && !inode->blocker.has_value()) {
    [[maybe_unused]] bool added = genNode->state.addWaiter();
    assert(added);
    inode->blocker = std::make_pair(from, genNode);
    genNode->andThenAsync([inode, this] {
      inode->blocker.reset();
      processImplNodeTask(inode);
    });
  }
  g.numWorkItems.fetch_add(1);
  scheduleImplNode(newFuncNode);
  return ElaborationState::skipNode();
}

//===----------------------------------------------------------------------===//
// Elaborator::bundleOffloadModules
//===----------------------------------------------------------------------===//

ErrorTreeOrSuccess Elaborator::bundleOffloadModules() {
  return sortAndBundleOffloadOps(compileOffloadOps.get(), oldSymTab,
                                 [&](CompileOffloadOp op, StringAttr name) {
                                   return bundleCompileOffloadOp(op, name);
                                 });
}

//===----------------------------------------------------------------------===//
// Offload launch locations
//===----------------------------------------------------------------------===//

/// When `gen` is the generator an offload compilation starts from, return
/// `err` as called from the host location that requested the compilation.
static ErrorTree addOffloadLaunchLoc(GeneratorOpInterface gen, ErrorTree err) {
  auto launchLoc = gen->getAttrOfType<LocationAttr>(
      CompileOffloadOp::getLaunchLocAttrName());
  if (!launchLoc)
    return err;
  Location loc = DebugInfo::appendCallee(
      launchLoc, DebugInfo::flattenCallSites(err.getLoc()));
  return ErrorTree(loc, err.takeError(), err.getCauses());
}

//===----------------------------------------------------------------------===//
// Elaborator::bundleCompileOffloadOp
//===----------------------------------------------------------------------===//

ErrorTreeOrSuccess Elaborator::bundleCompileOffloadOp(CompileOffloadOp op,
                                                      StringAttr name) {

  TargetInfoAttr target =
      cast<TargetParamAttr>(op.getTargetTypeAttr()).getTarget();
  EmitAs emissionKind = cast<EmitAsAttr>(op.getEmissionKindAttr()).getValue();

  StringRef emissionOptionsStr =
      cast<StringAttr>(op.getEmissionOptionAttr()).getValue();

  StringRef emissionLinkOptionsStr =
      cast<StringAttr>(op.getEmissionLinkOptionAttr()).getValue();

  ErrorTreeOr<OffloadFunc> offloadFuncOr = extractOffloadFunc(op, oldSymTab);
  if (offloadFuncOr.isError())
    return offloadFuncOr.takeError();
  auto [symbol, func] = offloadFuncOr.takeValue();

  MLIRContext *ctx = op.getContext();

  // Specialize the generator with another target by slicing it and its
  // transitive dependencies out of the IR and re-invoking the elaborator. If it
  // turns out that the specialization has more than one implementation, then
  // the elaborator invocation will fail due to multiple implementations of a
  // primary generator, and the functor will return an error.

  DictionaryAttr targetAttrs = op.getTargetAttrsAttr();

  Location launchLoc = getOffloadLaunchLoc(op);

  targetOffloadInfos.modify([&](auto &info) {
    OffloadInfo::Group &offloadInfo =
        info[target].groups[makeOffloadGroupKey(op)];
    offloadInfo.emissionOptions = emissionOptionsStr;
    offloadInfo.emissionLinkOptions = emissionLinkOptionsStr;
    offloadInfo.targetAttrs = targetAttrs;

    // Slice out a pre-elaboration module for the new target to compile for.
    ExportMap &exportedSymbols = offloadInfo.exportedSymbols;
    exportedSymbols.insert_or_assign(func.getSymNameAttr(),
                                     ExportKind::Exported);

    if (targetAttrs) {
      // Function symbols referenced only from `target_attrs` (e.g. window
      // transform functions) have no SSA use in the slice, so a `NotExported`
      // entry would be DCEd; export them.
      //
      // `insert_or_assign` upgrades a symbol the param replacers below reached
      // first, and `Exported` is external linkage in the artifact, not just
      // liveness. That is deliberate -- reachable only through an attribute,
      // the symbol has nothing else to keep it alive -- but it does mean the
      // same callee linked differently depending on how it is referenced.
      mlir::AttrTypeWalker attrWalker;
      attrWalker.addWalk([&](FuncSymbolAttr ref) {
        exportedSymbols.insert_or_assign(ref.getSymbol().getRootReference(),
                                         ExportKind::Exported);
      });
      attrWalker.walk(targetAttrs);
    }

    // Make sure to slice out anything referenced in the input parameters. When
    // generator references are instantiated in the standalone module, they are
    // instantiated with the new target.
    mlir::AttrTypeReplacer replacer;
    replacer.addReplacement(
        [&](FuncSymbolAttr ref)
            -> std::optional<std::pair<Attribute, WalkResult>> {
          if (ref.getSymbol() != symbol.getSymbol())
            exportedSymbols.insert(
                {ref.getSymbol().getRootReference(), ExportKind::NotExported});
          return std::nullopt;
        });
    replacer.addReplacement(
        [&](TypeGeneratorRefAttr ref)
            -> std::optional<std::pair<Attribute, WalkResult>> {
          exportedSymbols.insert(
              {ref.getSymbol().getRootReference(), ExportKind::NotExported});
          return std::nullopt;
        });
    replacer.addReplacement(
        [&](TypeInstanceRefAttr ref)
            -> std::optional<std::pair<Attribute, WalkResult>> {
          // Upgrade the instance reference to a generator reference so that we
          // may slice out the struct generator. We do not support slicing out
          // instances yet (see WEASOOM for more details).
          ImplNode *impl = lookupImplNode(ref.getSymbol());
          auto gen = cast<StructGeneratorOp>(impl->parent->gen);
          TypeGeneratorRefAttr genRef = TypeGeneratorRefAttr::get(
              SymbolRefAttr::get(gen.getSymNameAttr()),
              impl->parent->inputParams, gen.getMetaType());
          Attribute newGenRef = replacer.replace(genRef);
          return std::make_pair(newGenRef, WalkResult::skip());
        });
    symbol = cast<TypedAttr>(replacer.replace(TypedAttr(symbol)));

    // The replacer above reaches the offload function's parameters only, so a
    // struct referenced solely by `opaque_plugin` would never be exported.
    // `compileOffloads` stamps the rewritten target on the slice.
    if (target.getOpaquePlugin()) {
      offloadInfo.slicedTarget =
          dyn_cast_or_null<TargetInfoAttr>(replacer.replace(Attribute(target)));
    }

    auto iter =
        offloadInfo.symbols.insert({func, OffloadInfo::Group::SymbolInfo{}})
            .first;

    std::optional<StringAttr> sourceName;
    if (auto srcName = func.getSourceName())
      sourceName = StringAttr::get(ctx, *srcName);

    auto pair = iter->second.insert(
        {symbol.getInstantiatedFuncSymbol(),
         OffloadInfo::KernelInfo{
             name, offloadInfo.numKernels, {}, sourceName, launchLoc}});

    if (pair.second)
      offloadInfo.numKernels += 1;

    // Ops that offload the same kernel arrive in no fixed order. Keeping the
    // first launch in the source makes the error trace the same in every run.
    if (DebugInfo::isBeforeInSource(launchLoc, pair.first->second.launchLoc))
      pair.first->second.launchLoc = launchLoc;

    pair.first->second.emissionKinds.insert(emissionKind);

    OpBuilder b(ctx);
    op.setKernelIDAttr(b.getIndexAttr(pair.first->second.kernelId));
  });
  return success();
}

//===----------------------------------------------------------------------===//
// Elaborator::getOffloadLaunchLoc
//===----------------------------------------------------------------------===//

Location Elaborator::getOffloadLaunchLoc(CompileOffloadOp op) {
  Location loc = DebugInfo::flattenCallSites(op.getLoc());
  DenseMap<ParamNode *, DenseMap<ParamNode *, std::vector<Location>>> &graph =
      callInstantiationGraph.get();
  DenseSet<ParamNode *> visited;
  ParamNode *node = compileOffloadNodes.get().lookup(op.getOperation());
  while (node && visited.insert(node).second) {
    auto callers = graph.find(node);
    if (callers == graph.end())
      break;

    // Callers come in no fixed order, so pick the first call site in the
    // source and break ties by mangled name.
    ParamNode *caller = nullptr;
    Location callLoc = loc;
    for (auto &[candidate, locs] : callers->second) {
      if (visited.contains(candidate))
        continue;
      for (Location candidateLoc : locs) {
        bool isFirst =
            !caller || DebugInfo::isBeforeInSource(candidateLoc, callLoc);
        if (!isFirst && !DebugInfo::isBeforeInSource(callLoc, candidateLoc)) {
          isFirst = candidate->getMangledName().getValue() <
                    caller->getMangledName().getValue();
        }
        if (isFirst) {
          caller = candidate;
          callLoc = candidateLoc;
        }
      }
    }
    if (!caller || (!options.elaborationErrorIncludePrelude &&
                    isLocationInPrelude(callLoc)))
      break;
    loc = DebugInfo::appendCallee(callLoc, loc);
    node = caller;
  }
  return loc;
}

//===----------------------------------------------------------------------===//
// Elaborator::processCompileOffload
//===----------------------------------------------------------------------===//

ElaborationState Elaborator::processCompileOffload(ImplNode *parent,
                                                   CompileOffloadOp op) {

  SmallVector<NamedAttribute> newAttrs;
  bool changedAttrs = false;
  for (const NamedAttribute &namedAttr : op->getAttrs()) {
    Attribute value;
    HANDLE_EVALUATOR_CONC(value, parent, op->getLoc(), namedAttr.getValue());
    newAttrs.emplace_back(namedAttr.getName(), value);
    changedAttrs |= namedAttr.getValue() != newAttrs.back().getValue();
  }
  if (changedAttrs)
    op->setAttrs(newAttrs);

  ErrorTreeOr<OffloadFunc> offloadFuncOr = extractOffloadFunc(op, oldSymTab);
  if (offloadFuncOr.isError()) {
    parent->setToError(offloadFuncOr.takeError());
    return ElaborationState::error();
  }
  auto [symbol, offloadGenerator] = offloadFuncOr.takeValue();

  // If `func` is a transparent thunk, reroute the offload to its wrapped
  // function so the offload side compiles the user's kernel directly. Mutating
  // the op here keeps `bundleCompileOffloadOp` thunk-agnostic.
  if (auto thunkCallee = parent->getEvaluator().resolveTransparentThunkCallee(
          offloadGenerator, symbol, op.getLoc())) {
    if (thunkCallee->isError()) {
      parent->setToError(thunkCallee->takeError());
      return ElaborationState::error();
    }
    FuncSymbolGenerator calleeSym = thunkCallee->takeValue();
    if (!calleeSym)
      return ElaborationState::skipNode();
    op.setFuncAttr(calleeSym);
  }

  compileOffloadOps.modify([&](auto &set) { set.insert(op); });
  compileOffloadNodes.modify(
      [&](auto &map) { map.try_emplace(op.getOperation(), parent->parent); });

  return ElaborationState::advance();
}

//===----------------------------------------------------------------------===//
// processDeferredOp
//===----------------------------------------------------------------------===//

/// Replace every `DeferredAttr` in `a` with its wrapped attribute.
static Attribute stripDeferredAttrs(Attribute a) {
  mlir::AttrTypeReplacer replacer;
  replacer.addReplacement(
      [](DeferredAttr attr) -> std::pair<Attribute, WalkResult> {
        return {attr.getAttr(), WalkResult::advance()};
      });
  return replacer.replace(a);
}

/// Print one deferred-string fragment to `os`: a bare `StringAttr` (raw, no
/// quotes) or a `ToStringDeferredAttr` (unwrapped, honoring its elide-type
/// request, with the same no-quotes rule when the wrapped value is a string).
/// Returns false if `a` is neither, leaving the fallback to the caller.
static bool printDeferredFragment(Attribute a, llvm::raw_ostream &os) {
  if (auto strAttr = dyn_cast<StringAttr>(a)) {
    os << strAttr.str();
    return true;
  }
  if (auto toStr = dyn_cast<ToStringDeferredAttr>(a)) {
    Attribute val = toStr.getAttr();
    bool elideType = toStr.getNeedElideType() != nullptr;
    if (auto sv = dyn_cast<StringAttr>(val); sv && elideType)
      os << sv.str();
    else
      val.print(os, elideType);
    return true;
  }
  return false;
}

ElaborationState Elaborator::processDeferredOp(ImplNode *inode, DeferredOp op) {
  Location loc = op.getLoc();

  // F-string MLIR op: template lives in `opName`. Concretize result types,
  // inline any `%param<N>` placeholders, then parse via the shared helper.
  if (KGEN::isFStringTemplate(op.getOpName())) {
    SmallVector<Type> resultTypes;
    resultTypes.reserve(op->getNumResults());
    for (Type t : op->getResultTypes()) {
      Type concrete;
      HANDLE_EVALUATOR_CONC(concrete, inode, loc, t);
      resultTypes.push_back(concrete);
    }
    OpBuilder b(op);
    SmallVector<Value> operands(op.getOperands().begin(),
                                op.getOperands().end());

    // `fstring_params` carries the comptime-PValue substitutions; skip
    // entirely when no `%param<N>` marker survived (the common case).
    std::string templateStr = op.getOpName().str();
    if (templateStr.find("%param<") != std::string::npos) {
      // Strip `#kgen.deferred<…>` wrappers so we print bare values.
      Attribute opAttrsConc;
      HANDLE_EVALUATOR_CONC(opAttrsConc, inode, loc, op.getOpAttrs());
      opAttrsConc = stripDeferredAttrs(opAttrsConc);
      auto opAttrsDict = dyn_cast<DictionaryAttr>(opAttrsConc);
      auto params =
          opAttrsDict
              ? opAttrsDict.getAs<ArrayAttr>(KGEN::getFStringParamsAttrName())
              : ArrayAttr();
      if (params) {
        SmallVector<std::string> paramStrings;
        for (Attribute a : params) {
          std::string s;
          llvm::raw_string_ostream ss(s);
          if (!printDeferredFragment(a, ss))
            a.print(ss);
          paramStrings.push_back(std::move(s));
        }

        // Inline `%param<N>`; `%arg<N>` / `%type_of(arg<N>)` are left for
        // `lowerFStringMLIROp`. A malformed `%param<` means the emitter and
        // elaborator are out of sync (internal error).
        std::string paramErr;
        std::string substituted;
        llvm::raw_string_ostream sos(substituted);
        KGEN::scanFStringTemplate(
            templateStr, sos,
            [&](StringRef rest, llvm::raw_ostream &os) -> int {
              if (!rest.consume_front("param<"))
                return 0;
              size_t len = 0;
              while (len < rest.size() && llvm::isDigit(rest[len]))
                ++len;
              if (len == 0 || len >= rest.size() || rest[len] != '>') {
                paramErr = "internal: malformed `%param<...>` placeholder";
                return -1;
              }
              size_t n = 0;
              if (rest.slice(0, len).getAsInteger(10, n)) {
                paramErr =
                    "internal: failed to parse `%param` placeholder index";
                return -1;
              }
              if (n >= paramStrings.size()) {
                llvm::raw_string_ostream eos(paramErr);
                eos << "internal: `%param<" << n
                    << ">` references a parameter beyond the `fstring_params` "
                       "array (have "
                    << paramStrings.size() << " entries)";
                return -1;
              }
              os << paramStrings[n];
              return static_cast<int>(StringRef("param<").size() + len + 1);
            });
        if (!paramErr.empty()) {
          inode->setToError(ErrorTree(loc, paramErr));
          return failure();
        }
        templateStr = std::move(substituted);
      }
    }

    std::string errorMsg;
    Operation *parsedOp = KGEN::lowerFStringMLIROp(
        b, loc, templateStr, operands, resultTypes, errorMsg);
    if (!parsedOp) {
      inode->setToError(ErrorTree(loc, errorMsg));
      return failure();
    }
    op.replaceAllUsesWith(parsedOp);
    op->erase();
    return ElaborationState::advance();
  }

  Attribute dict;
  HANDLE_EVALUATOR_CONC(dict, inode, loc, op.getOpAttrs());
  assert(isa<DictionaryAttr>(dict) && "expected dictionary attribute");
  Attribute propsDict;
  if (auto props = op.getOpPropertiesAttr())
    HANDLE_EVALUATOR_CONC(propsDict, inode, loc, props);

  // At this point remove all deferred attributes by replacing them with their
  // content. It's essential to do this before operation is constructed,
  // otherwise attribute may not be set if it's not concretized.
  dict = stripDeferredAttrs(dict);
  if (propsDict)
    propsDict = stripDeferredAttrs(propsDict);

  // Do have to call to attr replacer again as AttrTypeReplacer does not visit
  // just replaced attribute and goes directly to its sub attributes. That
  // probably has to be fixed in upstream.
  mlir::AttrTypeReplacer concretizeAttrs;
  concretizeAttrs.addReplacement(
      [](AttrCtorDeferredAttr attr) -> std::pair<Attribute, WalkResult> {
        std::string attrString;
        llvm::raw_string_ostream os(attrString);
        // Print bare (no quotes); a StringAttr or elide-type string would
        // otherwise emit quotes that make the attribute parser fail.
        for (Attribute str : attr.getStrings()) {
          if (!printDeferredFragment(str, os))
            llvm_unreachable("unexpected attribute type");
        }
        SmallString<64> tmpBuf(attrString.begin(), attrString.end());
        tmpBuf.push_back(0);
        size_t bytesRead;
        Attribute resultAttr =
            mlir::parseAttribute(StringRef(tmpBuf).drop_back(),
                                 attr.getContext(), Type(), &bytesRead);
        if (!resultAttr)
          return {nullptr, WalkResult::interrupt()};
        return {resultAttr, WalkResult::advance()};
      });

  DiagnosticHandler handler(op.getContext());
  dict = concretizeAttrs.replace(dict);
  if (propsDict)
    propsDict = concretizeAttrs.replace(propsDict);

  if (handler.hasDiagnostics()) {
    // FIXME: Should report all errors encountered during construction of
    // attributes. Cannot do this now as ImplNode can only have one error.
    inode->setToError(
        ErrorTree(loc, "invalid MLIR attribute: " +
                           handler.getDiagnostics().back().str()));
    return failure();
  }

  OperationState state(loc, op.getOpName(), op.getOperands(),
                       op.getResultTypes());

  for (auto &attr : cast<DictionaryAttr>(dict))
    state.addAttribute(attr.getName(), attr.getValue());

  OpBuilder b(op);
  Operation *resultOp = b.create(state);

  if (propsDict) {
    if (failed(resultOp->setPropertiesFromAttribute(
            propsDict, [&]() { return resultOp->emitError(); }))) {
      inode->setToError(ErrorTree(loc, "failed to set properties on '" +
                                           op.getOpName() + "'"));
      return failure();
    }
  }

  // It's essential to elaborate result types are they're not going to be
  // elaborated later.
  for (auto [i, resultType] : llvm::enumerate(op->getResultTypes())) {
    Type type;
    HANDLE_EVALUATOR_CONC(type, inode, loc, resultType);
    resultOp->getResult(i).setType(type);
  }

  // NOTE: this operation is not verified at this stage. KGENVerifier,
  // which is invoked after Elaborator, will verify all operations
  // from dialects used by Mojo: KGEN, LIT, POP, NVVM, HLCF, ROCDL.

  DenseSet<StringAttr> inherentAttrs;
  inherentAttrs.insert_range(resultOp->getName().getAttributeNames());
  for (NamedAttribute &attr : state.attributes) {
    if (!inherentAttrs.contains(attr.getName())) {
      inode->setToError(ErrorTree(loc, "unexpected attribute '" +
                                           Twine(attr.getName().getValue()) +
                                           "' on operation"));
      return failure();
    }
  }

  op.replaceAllUsesWith(resultOp);
  op->erase();
  return ElaborationState::advance();
}

//===----------------------------------------------------------------------===//
// Elaborator::diagnoseAndBreakRecursion
//===----------------------------------------------------------------------===//

namespace {
/// This struct represents an edge in the partially instantiated concrete
/// callgraph in the elaborator. It is represented as a pointer to one of the
/// dependencies of a ParamNode. Note that the edge actually acts as a "node" as
/// far as `llvm::GraphTraits` is concerned. It preserves the same graph
/// properties, but this allows us to iterate over edges in graph SCCs, which is
/// what we want to do.
struct GraphEdge {
  /// In the graph edge, this ParamNode represents the caller node.
  ParamNode *pnode;
  /// This is the index into the concatenated range over
  /// `[*dependencies, blocker]` pointing to the callee ParamNode.
  size_t depIdx;

  /// This function returns the callee ParamNode by indexing into the
  /// appropriate dependency list.
  ParamNode *getPointee() const {
    auto &inode = pnode->impl;
    if (depIdx < inode.dependencies.size())
      return inode.dependencies[depIdx].second;
    return inode.blocker->second;
  }
  /// Return the location on the callee side representing where the edge
  /// originates from, to be used for diagnostic reporting.
  Location getLoc() const {
    auto &inode = pnode->impl;
    if (depIdx < inode.dependencies.size())
      return inode.dependencies[depIdx].first;
    return inode.blocker->first;
  }
  /// Return true if this edge is a blocker/interpreter edge.
  bool isBlockerEdge() const {
    auto &inode = pnode->impl;
    // Try to find the node in the scc that can break the scc loop.
    // This node should not be an already errored out node since
    // we may break it previously and marked it as errored, we don't
    // want to keep breaking the same node then come back
    // to enter an infinite loop here.
    return depIdx >= inode.dependencies.size() && !inode.recordedError();
  }

  // Comparison operators for GraphTraits.
  bool operator==(const GraphEdge &rhs) const {
    return pnode == rhs.pnode && depIdx == rhs.depIdx;
  }
  bool operator!=(const GraphEdge &rhs) const { return !(*this == rhs); }

  /// Iterate over the children of the edge by iterating the dependencies of the
  /// callee node. This returns the first dependency.
  GraphEdge begin() const {
    ParamNode *next = getPointee();
    return {next, 0};
  }
  /// Iterate over the children of the edge by iterating the dependencies of the
  /// callee node. This returns the past-the-end iterator, where the index is
  /// equal to the number of dependencies.
  GraphEdge end() const {
    ParamNode *next = getPointee();
    ImplNode &inode = next->impl;
    return {next, inode.dependencies.size() + inode.blocker.has_value()};
  }

  /// GraphEdge is its own iterator.
  GraphEdge operator*() const { return *this; }

  // Increment operators required by GraphTraits.
  GraphEdge operator++() {
    ++depIdx;
    return *this;
  }
  GraphEdge operator++(int) {
    GraphEdge tmp = *this;
    ++*this;
    return tmp;
  }
};

/// This struct just wraps the root nodes and edges of the partial expansion
/// graph so we can iterate over them with GraphTraits.
struct PartialExpansionGraph {
  PartialExpansionGraph(ArrayRef<ParamNode *> roots) {
    // Gross hack to create a virtual root edge to all root generators.
    // This node has an edge to each of the root nodes.
    for (ParamNode *root : roots)
      virtualRoot.impl.dependencies.emplace_back(root->gen.getLoc(), root);

    // The base node just has an edge to the virtual root.
    baseNode.impl.dependencies.emplace_back(roots.front()->gen.getLoc(),
                                            &virtualRoot);
  }

  ParamNode virtualRoot;
  ParamNode baseNode;
};
} // namespace

namespace llvm {
template <>
struct DenseMapInfo<GraphEdge> {
  static unsigned getHashValue(GraphEdge node) {
    return DenseMapInfo<std::pair<ParamNode *, size_t>>::getHashValue(
        {node.pnode, node.depIdx});
  }
  static bool isEqual(GraphEdge lhs, GraphEdge rhs) { return lhs == rhs; }
};

template <>
struct GraphTraits<PartialExpansionGraph> {
  using NodeRef = GraphEdge;
  using ChildIteratorType = GraphEdge;

  static NodeRef getEntryNode(const PartialExpansionGraph &g) {
    return {const_cast<ParamNode *>(&g.baseNode), 0};
  }

  static ChildIteratorType child_begin(NodeRef node) { return node.begin(); }
  static ChildIteratorType child_end(NodeRef node) { return node.end(); }
};
} // namespace llvm

/// Build an error stack showing the recursion path that cannot be resolved.
static ErrorTree buildRecursionError(GraphEdge offending,
                                     ArrayRef<GraphEdge> edges,
                                     const DenseSet<GraphEdge> &inSCC) {
  SmallVector<GraphEdge> path;
  llvm::SmallDenseSet<GraphEdge, 4> edgesInPath;
  GraphEdge nextEdge = offending;

  // Find a path in the SCC that loops from `offending` back to itself.
  while (edgesInPath.insert(nextEdge).second) {
    GraphEdge it = nextEdge.begin();
    while (!inSCC.contains(*it)) {
      ++it;
      assert(it != nextEdge.end());
    }
    path.push_back(it);
    nextEdge = *it;
  }

  // Use the path to construct a stack of errors showing the user the path.
  ErrorTree err(offending.getLoc(), "function instantiation in parameter "
                                    "domain that recursively requires itself");
  ErrorTree *stack = &err;
  for (GraphEdge edge : path) {
    const char *diag = "recursively instantiated through here";
    if (path.size() == 1)
      diag = "function recursively calls itself in the parameter domain";
    else if (edge == offending)
      diag = "back to parameter domain function call here";

    stack->addCause({edge.getLoc(), diag});
    stack = &stack->getCauses().back();
  }
  return err;
}

bool Elaborator::diagnoseAndBreakRecursion(unsigned generation,
                                           ArrayRef<ParamNode *> roots) {
  PartialExpansionGraph graph(roots);

  // Re-used data structures to reduce memory pressure.
  DenseSet<GraphEdge> inSCC;
  std::vector<AnyAsyncValueRef> sccChains;
  llvm::SetVector<ParamNode *> sccNodes; // this one gets moved

  // These are the nodes we are going to reschedule at the end.
  std::vector<ImplNode *> reschedule;

  // A set of ParamNode that is waiting on a blocker.
  DenseSet<ParamNode *> waitingOnBlocker;
  auto isBlocking = [&](GraphEdge edge) {
    // If the edge src has a blocker or its dst has a blocker, then the edge is
    // blocked.
    return edge.pnode->impl.blocker.has_value() ||
           waitingOnBlocker.contains(edge.getPointee());
  };

  // Early increment since we will modify the graph as we go.
  for (auto sccIt = llvm::scc_begin(graph); !sccIt.isAtEnd();) {
    bool hasCycle = sccIt.hasCycle();
    std::vector<GraphEdge> scc = *sccIt;
    ++sccIt;

    // Classify before breaking, also run this before hasCycle check.
    bool blocking = llvm::any_of(scc, isBlocking);
    if (blocking)
      for (GraphEdge edge : scc)
        waitingOnBlocker.insert(edge.pnode);

    if (!hasCycle)
      continue;

    // First build a set of edges in the SCC for convenient lookup.
    inSCC.clear();
    sccChains.clear();
    std::optional<GraphEdge> badEdge;
    for (GraphEdge edge : scc) {
      inSCC.insert(edge);
      sccNodes.insert(edge.pnode);
      // Check if we have an invalid edge in the SCC.
      if (edge.isBlockerEdge())
        badEdge = edge;
    }
    // If we found an invalid edge, diagnose and set an error. Mark the node as
    // completed with an error.
    if (badEdge) {
      ImplNode *inode = &badEdge->pnode->impl;
      inode->setToError(buildRecursionError(*badEdge, scc, inSCC));
      inode->stack.clear();
      reschedule.push_back(inode);
      break;
    }

    // If this SCC is waiting on a blocker, don't schedule it.
    if (blocking) {
      sccNodes.clear();
      continue;
    }

    // Now, we break all the edges in the SCC for each node in the SCC.
    for (ParamNode *node : sccNodes) {
      ImplNode *inode = &node->impl;
      std::vector<std::pair<Location, ParamNode *>> newDeps;
      for (auto [idx, dep] : llvm::enumerate(inode->dependencies)) {
        if (!inSCC.contains(GraphEdge{node, idx}))
          newDeps.push_back(dep);
        else
          inode->sccRemovedDeps.push_back(dep);
      }

      // Decrement the number of dependencies and set the new dependencies.
      inode->numDependencies -=
          (inode->dependencies.size() - newDeps.size() - 1);
      inode->dependencies = std::move(newDeps);
      inode->sccCh = AsyncValueRef<Chain>::allocate(cpuDevice);
      sccChains.push_back(inode->sccCh.copy());
      reschedule.push_back(inode);
    }

    // When all of them are done as individual nodes, they will reset their
    // dependency counter to 1 and wait for all chains to complete. Then
    // propagateSCCErrors spreads errors across the SCC before any node
    // finalizes.
    AsyncRT::andThenAsyncMoving(sccChains,
                                [this, nodes = sccNodes.takeVector()](
                                    MutableArrayRef<AnyAsyncValueRef>) {
                                  propagateSCCErrors(nodes);
                                  for (ParamNode *node : nodes)
                                    completeImplNodeProcessing(&node->impl);
                                });
  }

  // Now reschedule the nodes outside the loop to avoid races.
  for (ImplNode *inode : reschedule) {
    g.numWorkItems.fetch_add(1);
    scheduleImplNode(inode);
  }
  return !reschedule.empty();
}

//===----------------------------------------------------------------------===//
// Elaborator::run
//===----------------------------------------------------------------------===//

/// Replaces `op` with its offload compilation result, or returns an error if
/// `compiledOffload` has no result for it. Several threads call this at once,
/// so it only reads `compiledOffload`.
static std::optional<ErrorTree> rewriteCompileOffloadOp(
    CompileOffloadOp op, Location loc,
    const DenseMap<TargetInfoAttr,
                   llvm::DenseMap<std::string,
                                  DenseMap<uint64_t, OffloadCompilationResult>>>
        &compiledOffload) {
  auto kernelId = cast<IntegerAttr>(op.getKernelIDAttr()).getInt();
  EmitAs emissionKind = cast<EmitAsAttr>(op.getEmissionKindAttr()).getValue();
  TargetInfoAttr target =
      cast<TargetParamAttr>(op.getTargetTypeAttr()).getTarget();
  std::string groupKey = makeOffloadGroupKey(op);

  auto targetIter = compiledOffload.find(target);
  if (targetIter == compiledOffload.end())
    return ErrorTree(loc, "compile offload result missing target");

  auto iter0 = targetIter->second.find(groupKey);
  if (iter0 == targetIter->second.end())
    return ErrorTree(loc, "compile offload result missing emissionOptions \"" +
                              groupKey + "\"");

  auto iter = iter0->second.find(kernelId);
  if (iter == iter0->second.end())
    return ErrorTree(loc, "compile offload result missing kernelId " +
                              std::to_string(kernelId));

  if (auto error = materializeOffloadResult(
          op, iter->second.contents.lookup(emissionKind),
          iter->second.moduleNames.lookup(emissionKind)))
    return error.takeError();
  return std::nullopt;
}

bool Elaborator::checkCodeGenUnreachable(ModuleOp module,
                                         DenseSet<StringAttr> &usedSymbols,
                                         ErrorLimit &errorLimit,
                                         SymbolTable &symtab) {
  DenseMap<InstantiatedOpInterface, ParamNode *> nodeMap;
  for (auto &node : llvm::make_second_range(concreteNodes.get())) {
    nodeMap.insert({node->inst, node->parent});
  }

  std::function<void(ParamNode *, Location, ErrorTree, DenseSet<ParamNode *> &)>
      emitError = [&](ParamNode *node, Location loc, ErrorTree cause,
                      DenseSet<ParamNode *> &seenParents) -> void {
    DenseMap<ParamNode *, DenseMap<ParamNode *, std::vector<Location>>> &graph =
        callInstantiationGraph.get();
    auto iter = graph.find(node);
    if (iter == graph.end() || iter->second.empty() ||
        seenParents.contains(node)) {
      emitLimitedError(
          [&] {
            return addOffloadLaunchLoc(node->gen, std::move(cause))
                .emit([](Location loc) { return mlir::emitError(loc); },
                      "call expansion failed",
                      options.elaborationErrorIncludePrelude);
          },
          errorLimit);
      return;
    }
    seenParents.insert(node);
    DenseMap<ParamNode *, std::vector<Location>> &parents = iter->second;
    for (auto &[parent, locs] : parents) {
      // callInstantiationGraph can have cycles for recursive function calls at
      // cpuDevice (with proper cpuDevice leaf condition which is totally legal)
      // Stop recursing to the parent while emitting the errors if the parent
      // has already seen.

      std::string str = printSimpleParamAttrValues(
          parent->gen.getInputParams(), parent->inputParams,
          options.elaborationErrorVerbose);
      std::string msg = "call expansion failed";
      if (!str.empty())
        msg += " with parameter value(s): " + str;

      for (auto loc : locs) {
        emitError(parent, loc, ErrorTree(loc, Twine(msg), cause.copy()),
                  seenParents);
      }
    }
  };

  bool result = true;
  for (auto name : usedSymbols) {
    // Check all the live functions.
    if (auto func = symtab.lookup<FuncOp>(name)) {
      func->walk([&](CodeGenReachableOp op) {
        auto cond = cast<IntegerAttr>(op.getCond());
        if (cond.getValue().isZero()) {
          // Emit error;
          auto iter = nodeMap.find(func);
          assert(iter != nodeMap.end());
          DenseSet<ParamNode *> seenParents;

          emitError(
              iter->second, op->getLoc(),
              ErrorTree(op.getLoc(),
                        "codegen unreachable: " +
                            cast<StringAttr>(op.getMessageAttr()).getValue()),
              seenParents);
          result = false;
        }
      });
    }
  }

  return result;
}

LogicalResult Elaborator::run(
    ModuleOp theModule,
    ArrayRef<std::pair<GeneratorOp, ParameterExprArrayAttr>> primaryGenerators,
    mlir::SymbolTableAnalysis &analysis) {
  // Find any kgen.func we have already - they're already elaborated, and we
  // do not want to re-process them. Add concrete ImplNodes for each one.
  for (FuncOp func : theModule.getOps<FuncOp>()) {
    (void)addConcreteFunc(func, func.getSymNameAttr(), concreteNodes.get());
    addRegion(func.getBodyRegion());
  }

  std::vector<AnyAsyncValueRef> primaryChs;
  std::vector<std::unique_ptr<ImplNode>> rootNodes;
  std::vector<ParamNode *> primaryNodes;
  primaryChs.reserve(primaryGenerators.size());
  primaryNodes.reserve(primaryGenerators.size());
  for (auto [gen, params] : primaryGenerators) {
    // This has no input parameters, so we can create the expansion node with
    // no input parameters.
    ParamNode *genNode = getOrCreateNode(params, gen, /*depth=*/0);
    primaryNodes.push_back(genNode);

    // Create a special root node for this primary generator.
    ImplNode *root =
        rootNodes.emplace_back(std::make_unique<ImplNode>(genNode)).get();

    // Now we can begin to construct the expansion tree rooted at this
    // generator. Emit as many errors as possible.
    g.numWorkItems.fetch_add(1);
    scheduleImplNode(root);
    primaryChs.push_back(genNode->copy());
  }

  // Process all current work.
  {
    VerboseCompilerTimeTraceScope traceScope("doElaboration");
    unsigned cycleGeneration = 0;
    while (true) {
      signalWorklist();
      AsyncRT::await(g.worklistCh);
      assert(g.numWorkItems == 0);

      // Check if all primary generators are done. If so, break.
      if (llvm::all_of(primaryChs, [](auto &ch) { return ch.isReady(); }))
        break;
      g.numWorkItems = 1;

      // Re-initialize the worklist chain.
      g.worklistCh = AsyncValueRef<Chain>::allocate(cpuDevice);

      // The only other possibility is a cycle due to recursion.
      if (diagnoseAndBreakRecursion(++cycleGeneration, primaryNodes))
        continue;
      // Anything else indicates a bug/race condition.
      llvm_unreachable("no work left, no deferred search, and no recursion?");
    }
  }

  // Check for any errors and emit them. Emit as many errors as possible.
  bool failed = false;
  ErrorLimit errorLimit{.errorLimit = options.elaborationErrorLimit,
                        .errorCount = 0};

  for (ParamNode *genNode : primaryNodes) {
    ErrorTreeOrSuccess err = genNode->collectErrorsOrSuccess();
    if (err.isError()) {
      failed = true;
      emitLimitedError(
          [&]() {
            return addOffloadLaunchLoc(genNode->gen, err.takeError())
                .emit([](Location loc) { return mlir::emitError(loc); },
                      "call expansion failed",
                      options.elaborationErrorIncludePrelude);
          },
          errorLimit);
    }
  }

  if (failed) {
    g.eraseNodeInst = true;
    return failure();
  }

  ErrorTreeOrSuccess bundleOr = bundleOffloadModules();

  if (bundleOr.isError()) {
    emitLimitedError(
        [&]() {
          return bundleOr.takeError().emit(
              [](Location loc) { return mlir::emitError(loc); },
              "Bundle CompileOffload failed.",
              options.elaborationErrorIncludePrelude);
        },
        errorLimit);

    g.eraseNodeInst = true;
    return failure();
  }

  // Compile the offload functions here.
  MLIRContext *ctx = theModule.getContext();
  DiagnosticHandler handler(ctx, /*capturePerThread=*/false);
  ElaboratorCompileOffloadRetType compiledOffloadOr = compileOffloadFn(
      theModule, targetOffloadInfos.get(), oldSymTab, options, getOptions());
  // Release the handler from MLIRContext
  handler.release();
  if (compiledOffloadOr.isError()) {
    ErrorTree compileOffloadError(theModule->getLoc(),
                                  compiledOffloadOr.takeError());

    emitLimitedError(
        [&]() {
          return std::move(compileOffloadError)
              .emit([](Location loc) { return mlir::emitError(loc); },
                    "Compile offload failed.",
                    options.elaborationErrorIncludePrelude);
        },
        errorLimit);

    g.eraseNodeInst = true;
    handler.emitDiagnostics([&](Diagnostic &diag) {
      // Emit diagnostics using another diagnostic handler that should be set.
      theModule->getContext()->getDiagEngine().emit(std::move(diag));
    });
    return failure();
  }

  DenseMap<
      TargetInfoAttr,
      llvm::DenseMap<std::string, DenseMap<uint64_t, OffloadCompilationResult>>>
      compiledOffload = compiledOffloadOr.takeValue();

  // The fill step runs after renameFunctions below, anchored to pre-rename syms
  // so that @__name renaming does not break the host-stub lookup.

  // Cleanup pass - we want to remove generators and interfaces by replacing
  // them with their concrete implementations. Only handle the primary
  // generators - everything else we don't care about.
  // Sort instantiations of each generator to ensure we have a deterministic
  // output in multithreaded execution.
  auto *newBlock = new Block;
  llvm::MapVector<GeneratorOpInterface, std::vector<InstantiatedOpInterface>>
      genInstantiations;
  for (Operation &op : llvm::make_early_inc_range(*theModule.getBody())) {
    if (auto gen = dyn_cast<GeneratorOpInterface>(op)) {
      genInstantiations[gen];
    } else {
      op.remove();
      newBlock->push_back(&op);
    }
  }
  for (ParamNode &node :
       llvm::make_pointee_range(llvm::make_second_range(g.nodes.get()))) {
    VerboseCompilerTimeTraceScope traceScope(
        "processGen", [name = node.gen.getName()] { return name.str(); });
    // Erase all erroneous instances.
    if (node.impl.recordedError()) {
      node.impl.inst.erase();
      continue;
    }

    genInstantiations[node.gen].push_back(node.impl.inst);
  }

  // Now reorder all instantiations of each generator to be deterministic.
  for (auto &[gen, instantiations] : genInstantiations) {
    llvm::sort(instantiations,
               [](InstantiatedOpInterface lhs, InstantiatedOpInterface rhs) {
                 return lhs.getName() < rhs.getName();
               });
    for (InstantiatedOpInterface inst : instantiations)
      newBlock->push_back(inst);
  }

  // Sort and then push on all the deferred functions.
  llvm::sort(deferredSymbols, [](FuncOp lhs, FuncOp rhs) {
    return lhs.getSymName() < rhs.getSymName();
  });
  for (FuncOp func : deferredSymbols)
    newBlock->push_back(func);

  // Keep the old module body alive for checkCodeGenUnreachable erroring.
  mlir::OwningOpRef<mlir::ModuleOp> tmpModule =
      mlir::ModuleOp::create(theModule->getLoc());
  theModule.getBody()->moveBefore(tmpModule->getBody());

  // Update the symbol table with the new one.
  theModule.getBodyRegion().push_back(newBlock);

  renameFunctions(theModule, sanitizesSymbolNames(target), failed);

  // Rewrite each top-level op in parallel. Emit the errors afterward, in module
  // order, so the error limit keeps the same errors at every thread count.
  SmallVector<Operation *, 0> topLevelOps;
  for (Operation &op : theModule.getOps())
    topLevelOps.push_back(&op);
  SmallVector<SmallVector<ErrorTree>, 0> rewriteErrors = parallelMap(
      theModule->getContext(), topLevelOps, [&](Operation *topLevelOp) {
        SmallVector<ErrorTree> errors;
        topLevelOp->walk([&](Operation *op) {
          if (auto offloadOp = dyn_cast<CompileOffloadOp>(op)) {
            // Plug offload compilation results as strings back to the
            // elaborated IR.
            if (std::optional<ErrorTree> error = rewriteCompileOffloadOp(
                    offloadOp, theModule.getLoc(), compiledOffload))
              errors.push_back(std::move(*error));
          } else if (auto isCompileTime =
                         dyn_cast<IsRunInComptimeInterpreterOp>(op)) {
            // Rewrite IsCompileTimeOp to cpuDevice value as always false.
            OpBuilder b(op);
            isCompileTime->replaceAllUsesWith(ParamConstantOp::create(
                b, op->getLoc(),
                SIMDAttr::getScalarBool(b.getContext(), false)));
            op->erase();
          }
        });
        return errors;
      });
  for (SmallVector<ErrorTree> &errors : rewriteErrors) {
    for (ErrorTree &error : errors) {
      emitLimitedError(
          [&] {
            return std::move(error).emit(
                [](Location loc) { return mlir::emitError(loc); },
                "Compile offload failed.",
                options.elaborationErrorIncludePrelude);
          },
          errorLimit);
      failed = true;
    }
  }

  for (Operation &op : theModule.getOps())
    if (op.hasTrait<OpTrait::SymbolTable>())
      analysis.getSymbolTables().invalidateSymbolTable(&op);

  oldSymTab = SymbolTable(theModule);

  DenseSet<StringAttr> usedSymbols = getUsedSymbols(analysis, theModule);

  failed |=
      !checkCodeGenUnreachable(theModule, usedSymbols, errorLimit, oldSymTab);

  if (config.printStats) {
    reportElaborationStats(target.isGPU(), options,
                           std::move(comptimeForStats.get()),
                           std::move(interpreterCalls.get()));
  }

  return success(!failed);
}

//===----------------------------------------------------------------------===//
// ElaborateGeneratorsPass
//===----------------------------------------------------------------------===//

namespace M::KGEN {
#define GEN_PASS_DEF_ELABORATEGENERATORS
#define GEN_PASS_DEF_RESOLVEINCLUDES
#include "Mojo/KGENPasses.h.inc"
} // namespace M::KGEN

namespace {

/// Run the elaborator as a pass. The elaborator requires imports to be
/// resolved, so first resolve imports and then elaborate.
class ElaborateGeneratorsPass
    : public KGEN::impl::ElaborateGeneratorsBase<ElaborateGeneratorsPass> {
public:
  ElaborateGeneratorsPass(const ElaborateGeneratorsOptions &elabOpts = {},
                          TargetInfoAttr target = nullptr,
                          const CompilationOptions &options = {},
                          ElaboratorCompileAsmFn compileAsmFn = {},
                          ElaboratorCompileOffloadFn compileOffloadFn = {})
      : ElaborateGeneratorsBase(elabOpts), target(target), options(options),
        compileAsmFn(std::move(compileAsmFn)),
        compileOffloadFn(std::move(compileOffloadFn)) {}

  void runOnOperation() override {
    ModuleOp theModule = getOperation();
    target = lookupTargetInfo(theModule);
    // Default to the host target if one was not specified
    if (!target) {
      ErrorOr<TargetInfoAttr> targetOr = getTargetInfoFor(
          theModule.getContext(), llvm::sys::getDefaultTargetTriple(),
          llvm::sys::getHostCPUName(), getHostCPUFeatures());
      if (targetOr.isError()) {
        mlir::emitError(UnknownLoc::get(theModule.getContext()),
                        targetOr.getError());
        return signalPassFailure();
      }

      target = targetOr.takeValue();
    }

    auto &analysis = getAnalysis<mlir::SymbolTableAnalysis>();
    auto &paramCache = getAnalysis<ParameterCollector::Analysis>();
    SymbolTable &symtab = analysis.getTopLevelSymbolTable();

    // Root elaboration on exports and global variables. These are the
    // generators that elaboration will start from. If there are no such
    // generators, then elaborate anything with no input parameters.
    llvm::SetVector<std::pair<GeneratorOp, ParameterExprArrayAttr>> roots;
    auto emptyParams = ParameterExprArrayAttr::get(&getContext(), {});
    for (Operation &op : theModule.getOps()) {
      if (auto gen = dyn_cast<GeneratorOp>(op);
          gen && gen.isExported() && gen.getInputParams().empty()) {
        roots.insert({gen, emptyParams});
      }
    }

    // Extract the top-level, parameterless generators from the main module.
    // These are the only generators that will be elaborated.
    if (roots.empty()) {
      for (auto gen : theModule.getOps<GeneratorOp>())
        if (gen.getInputParams().empty())
          roots.insert({gen, emptyParams});
    }

    // Elaboration is the compilation phase in which the IR goes from
    // target-non-specific to target-specific: in order to fully concretize
    // the IR, we must evaluate compile-time expressions, which is a
    // target-specific operation. Make the IR target-specific by attaching the
    // required target specification.
    if (TargetInfoAttr targetInfo = getTargetInfo(theModule))
      target = targetInfo;
    else
      setTargetInfo(theModule, target);

    // If the module is missing an environment attribute, set an empty one.
    if (!theModule->hasAttrOfType<EnvAttr>(EnvAttr::getEnvAttrName())) {
      theModule->setAttr(EnvAttr::getEnvAttrName(),
                         EnvAttr::get(DictionaryAttr::get(&getContext())));
    }

    ElaborateGeneratorsOptions config{maxDepth,
                                      elaborateDebugInfo,
                                      optimizeInterpreter,
                                      useParametricInterpreter,
                                      errorIncludePrelude,
                                      errorVerbose,
                                      loopUnrollingWarnThreshold,
                                      printStats};

    VerboseCompilerTimeTraceScope traceScope("elaborate-generators");
    options.elaborationErrorIncludePrelude = errorIncludePrelude;
    options.elaborationErrorVerbose = errorVerbose;
    options.elaborationMaxDepth = maxDepth;

    // The standalone pass can enable debug info without CompilationOptions.
    // Nested compile_assembly calls must preserve that debug info too.
    if (elaborateDebugInfo &&
        options.debugLevel == CompilationOptions::kNoDebug)
      options.debugLevel = CompilationOptions::kFullDebugInfo;

    // Now, construct and run the elaborator.
    if (useParametricInterpreter) {
      ParametricElaborator impl(symtab, paramCache, target, options,
                                compileAsmFn, compileOffloadFn, config);
      if (failed(impl.run(theModule, roots.takeVector())))
        return signalPassFailure();

      // Invalidate nested symbol tables and recompute a new top level symbol
      // table.
      for (Operation &op : theModule.getOps())
        if (op.hasTrait<OpTrait::SymbolTable>())
          analysis.getSymbolTables().invalidateSymbolTable(&op);
      symtab = SymbolTable(theModule);

    } else {
      Elaborator impl(symtab, paramCache, target, options, compileAsmFn,
                      compileOffloadFn, config);
      if (failed(impl.run(theModule, roots.takeVector(), analysis)))
        return signalPassFailure();
    }
  }

private:
  /// The compilation target.
  TargetInfoAttr target;
  /// The compilation options.
  CompilationOptions options;
  /// The functor used to compile a module to assembly.
  ElaboratorCompileAsmFn compileAsmFn;

  /// The functor used to compile bundled offload functions.
  ElaboratorCompileOffloadFn compileOffloadFn;
};
} // namespace

std::unique_ptr<mlir::Pass> KGEN::createElaborateGenerators(
    TargetInfoAttr target, const ElaborateGeneratorsOptions &elabOpts,
    const CompilationOptions &options, ElaboratorCompileAsmFn compileAsmFn,
    ElaboratorCompileOffloadFn compileOffloadFn) {
  return std::make_unique<ElaborateGeneratorsPass>(elabOpts, target, options,
                                                   std::move(compileAsmFn),
                                                   std::move(compileOffloadFn));
}
