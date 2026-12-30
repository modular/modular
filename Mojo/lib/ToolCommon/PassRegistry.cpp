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

#include "mlir/Pass/PassRegistry.h"
#include "Mojo/Compiler/KGENCompiler.h"
#include "Mojo/DepGraphDialect/DepGraphPasses.h"
#include "Mojo/ToolCommon/KGENPasses.h"
#include "Support/DebugInfoDialect/DebugInfoToLLVM/DebugInfoToLLVM.h"
#include "Support/DebugInfoDialect/Transforms/Passes.h"
#include "mlir/Conversion/IndexToLLVM/IndexToLLVM.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Transforms/Passes.h"

using namespace M;
using namespace KGEN;

void KGEN::registerDefaultKGENPasses(const std::string &cacheBaseExtra) {
  // Register the standard passes we want.
  mlir::registerCSEPass();
  mlir::registerCanonicalizerPass();
  // Registered by hand: mlir/Conversion/Passes.h, which declares the
  // register*Pass functions, links every conversion and dialect in MLIR.
  mlir::registerPass([] { return mlir::createConvertIndexToLLVMPass(); });
  mlir::registerPass([] { return mlir::createReconcileUnrealizedCastsPass(); });
  mlir::registerPrintOpStatsPass();
  mlir::registerStripDebugInfoPass();

  // Register opt passes.
  KGEN::registerApplyInliner();
  KGEN::registerArgPromotion();
  KGEN::registerCanonicalizer();
  KGEN::registerCSE();
  KGEN::registerCheckLifetimes();
  KGEN::registerDecomposeFunctionArguments();
  KGEN::registerEliminateDeadSymbols();
  KGEN::registerEliminateDuplicateFunctions();
  KGEN::registerEnsureNoParameters();
  KGEN::registerForceAlwaysInline();
  KGEN::registerFunctionStats();
  KGEN::registerHoistTrivialInvariants();
  KGEN::registerLiftAndFoldApply();
  KGEN::registerKGENVerifierPass();
  KGEN::registerLoopUnrolling();
  KGEN::registerLowerAsyncFunctions();
  KGEN::registerLowerCallingConventions();
  KGEN::registerLowerClosures();
  KGEN::registerLowerControlFlow();
  KGEN::registerLowerGlobalPOPToLLVM();
  KGEN::registerLowerArgConventions();
  KGEN::registerLowerLoops();
  KGEN::registerLowerHLCFToSCF();
  KGEN::registerLowerKGENToArith();
  KGEN::registerLowerKGENToLLVM();
  KGEN::registerLowerLIT();
  KGEN::registerLegalizePOPOperations();
  KGEN::registerLowerPOPToLLVM();
  KGEN::registerLowerSemanticCF();
  KGEN::registerMem2Reg();
  KGEN::registerMemoryCopyOptimizer();
  KGEN::registerRaiseForLoops();
  KGEN::registerRemoveUnusedParams();
  KGEN::registerReorderParamOps();
  KGEN::registerRotateLoops();
  KGEN::registerSROA();
  KGEN::registerSetFastMathFlags();
  KGEN::registerSimplifyCF();
  KGEN::registerStackReuse();
  KGEN::registerSynthesizeDebugInfo();
  KGEN::registerVerifyParameters();
  KGEN::registerLowerSuspensionPoints();
  KGEN::registerTargetSpecificLLVMLowering();
  KGEN::registerLowerToLLVMPipeline();
  KGEN::registerIPDF();
  KGEN::registerSCCP();
  KGEN::registerStripParserMetadata();
  DebugInfo::registerDebugInfoToLLVM();
  DebugInfo::registerDebugInfoStrip();
  DepGraph::registerDepGraphPasses();

  // Passes that require a runtime.
  mlir::registerPass([cacheBaseExtra] {
    return KGEN::createElaborateGeneratorsWithDefaultJIT(cacheBaseExtra);
  });
  KGEN::registerInlineParametric();
  KGEN::registerAutomaticInline();
  KGEN::registerDeadArgumentElimination();
  KGEN::registerUpdateMaterialization();
  KGEN::registerLowerVarAllocs();
  KGEN::registerInferFunctionAttrs();
}
