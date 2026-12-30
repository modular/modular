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

/// Adds the fusion rewrite patterns of `PatternFusion` (all-reduce, norm,
/// matmul, RoPE, SwiGLU and convolution fusions), with the merge of sibling
/// slices into the splits those patterns match. `registry` must outlive the
/// patterns.
void populateFusionPatterns(mlir::RewritePatternSet &patterns,
                            PackParamCache &cache,
                            M::DeviceRefAttr targetDeviceRef,
                            const MOGG::MojoRegistry &registry);

/// Adds the fusions that run after `populateFusionPatterns`' set:
/// `MatmulAddPattern`, which would otherwise take matmuls the transpose-B
/// patterns rewrite, and `MegaFFNNvfp4Pattern` and `MokaMegaFFNPattern` when
/// `enableMegaFFN`. Each fuses where a kernel for its composite is registered
/// for the device. `registry` must outlive the patterns.
void populateLateFusionPatterns(mlir::RewritePatternSet &patterns,
                                const MOGG::MojoRegistry &registry,
                                bool enableMegaFFN);

} // namespace M::MO
