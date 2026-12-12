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

#pragma once

#include "GraphCompiler/MODialect/MOOps.h"
#include "mlir/IR/PatternMatch.h"

namespace M::MOGG {
class MojoRegistry;
} // namespace M::MOGG

namespace M::MO {

/// Maps `(inputType, kgenParams)` to the packed-weight `TensorType` from a
/// matmul packing shape function, so each `MatmulConstBPattern` in a pass run
/// lowers it at most once per key.
class PackParamCache {
public:
  void put(MO::TensorType inputTy, mlir::DictionaryAttr kgenParams,
           MO::TensorType outputTy);

  /// Returns the cached packed weight type, or {} on miss.
  MO::TensorType get(MO::TensorType inputTy, mlir::DictionaryAttr kgenParams);

private:
  llvm::DenseMap<MO::TensorType,
                 llvm::DenseMap<mlir::DictionaryAttr, MO::TensorType>>
      cache;
};

/// Fuses `mo.allreduce.sum` + add + rms_norm + optional quantize_fp8 into a
/// single op; no-op if the chain does not match, or if no kernel is
/// registered for the device.
void applyFuseAllReduceAddRMSNormQuantFP8(MO::AllReduceSumOp allReduceOp,
                                          M::DeviceRefAttr targetDeviceRef,
                                          const MOGG::MojoRegistry &registry);

/// Fuses `mo.allreduce.sum` and the sandwich-norm boundary after it,
/// `rms_norm(add(rms_norm(summed), r))` or its scaled form
/// `rms_norm(mul(add(rms_norm(summed), r), s))`, into a single op; no-op if
/// the chain does not match, or if no kernel for the op resolves on every
/// device.
void applyFuseAllReduceRMSNormFusedResidualAdd(
    MO::AllReduceSumOp allReduceOp, const MOGG::MojoRegistry &registry);

/// Cross-boundary fuser for `mo.parallel { mo.bundled.allreduce.sum }`
/// followed by per-device add + rms_norm + quantize_fp8 chains outside
/// the parallel; no-op if no kernel is registered for the device.
void applyFuseParallelBundledAllReduceAddRMSNormQuantFP8(
    MO::BundledAllReduceSumOp bundledAllReduceOp,
    const MOGG::MojoRegistry &registry);

/// Adds the main fusion rewrite patterns (LayerNorm, RMSNorm fusions,
/// Matmul folds, RoPE, Conv-const, etc.). `registry` must outlive the
/// patterns.
void populateFusionPatterns(mlir::RewritePatternSet &patterns,
                            PackParamCache &cache,
                            M::DeviceRefAttr targetDeviceRef,
                            const MOGG::MojoRegistry &registry);

/// Adds `MatmulAddPattern`, which fuses where a kernel for
/// `mo.composite.matmul_add` is registered for the device. `registry` must
/// outlive the patterns.
void populateFusionMatmulAddPatterns(const MOGG::MojoRegistry &registry,
                                     mlir::RewritePatternSet &patterns);

/// Adds `MegaFFNNvfp4Pattern`, which fuses the two-op NVFP4 MoE FFN composite
/// chain into `mo.composite.mega_ffn_nvfp4` where a kernel for it is
/// registered for the device; the driver pass also requires the
/// `mega-ffn-enable` option. `registry` must outlive the patterns.
void populateFusionMegaFFNPatterns(const MOGG::MojoRegistry &registry,
                                   mlir::RewritePatternSet &patterns);

} // namespace M::MO
