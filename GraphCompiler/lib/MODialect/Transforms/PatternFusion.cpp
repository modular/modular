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

#include "GraphCompiler/MODialect/MODevices.h"
#include "GraphCompiler/MODialect/MOOps.h"
#include "GraphCompiler/MODialect/Patterns/Fusion.h"
#include "GraphCompiler/MOGGDialect/Analysis/MojoRegistry.h"
#include "GraphCompiler/MOGGDialect/MOGGDialect.h"
#include "GraphCompiler/MOGGDialect/MOGGPasses.h"
#include "GraphCompiler/MOGGDialect/Support/SplitSlicePatterns.h"
#include "MLRT/Driver/DeviceContext/DeviceContext.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#if defined(__APPLE__)
#include <pthread.h>
#endif

using namespace M;
using namespace M::MO;

namespace M::MOGG {

#define GEN_PASS_DEF_PATTERNFUSION
#include "GraphCompiler/MOGGDialect/MOGGPasses.h.inc"

namespace {

struct PatternFusionPass : public impl::PatternFusionBase<PatternFusionPass> {
  using PatternFusionBase::PatternFusionBase;

  void runOnOperation() override {
    MLIRContext *ctx = &getContext();

    M::DeviceRefAttr targetDeviceRef =
        targetDevice == "" ? nullptr
                           : M::DeviceRefAttr::get(ctx, targetDevice.getValue(),
                                                   targetDeviceId.getValue());

    MojoRegistry registry(getOperation()->getParentOfType<mlir::ModuleOp>());

    MO::GraphOp graphOp = getOperation();
    MO::PackParamCache cache;

    // Top-down, so an all-reduce claims the add and norm after it before the
    // norm fusions take them.
    RewritePatternSet patterns{ctx};
    MO::populateFusionPatterns(patterns, cache, targetDeviceRef, registry);
    mlir::GreedyRewriteConfig config;
    config.setUseTopDownTraversal(true);
    if (failed(applyPatternsGreedily(graphOp, std::move(patterns), config)))
      return signalPassFailure();

    // The splits fusion left lower back to slices, in a set of their own since
    // split-to-slice undoes slice-to-split; the late fusions run with them.
    RewritePatternSet latePatterns{ctx};
    latePatterns.add<SplitToSlicePattern<>>(ctx);
    MO::populateLateFusionPatterns(latePatterns, registry,
                                   enableMegaFFNPattern.getValue());
    if (failed(applyPatternsGreedily(graphOp, std::move(latePatterns))))
      return signalPassFailure();

    MO::synchronizeMetadataUpdates(graphOp);
  }
};

} // namespace

} // namespace M::MOGG
