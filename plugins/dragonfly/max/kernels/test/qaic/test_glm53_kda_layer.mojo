# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Builds `glm53_kda_layer_kernel` and `glm53_kda_layer_rows_kernel` for both
feed-forwards, and the head's `glm53_gemv_rows_kernel` and
`glm53_widen_f16_kernel`, for the target the build selects (aic100 or
aic200).

The layer ops' numerics are checked at TP8 on real weights, against the
separate ops they replace, by `tests/qaic/test_glm53_layer_op.py`; this file
is the kernel's compile coverage on both targets, which no other test has
until a graph instantiates it.
"""

from qaic_max.target import compile_info_npu

from builtin_kernels.qaic.glm53.head_gemv import (
    glm53_gemv_rows_kernel,
    glm53_widen_f16_kernel,
)
from builtin_kernels.qaic.glm53.kda_layer import (
    KdaLayerScratch,
    glm53_kda_layer_kernel,
    glm53_kda_layer_rows_kernel,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


def main() raises:
    comptime moe_kernel = glm53_kda_layer_kernel[
        DRAGONFLY_NUM_CORES,
        True,
        8,
        Float32(10.0),
        Float32(2.5),
        20,
        Float32(1e-6),
        Float32(1e-5),
        Float32(1e-5),
    ]
    comptime dense_kernel = glm53_kda_layer_kernel[
        DRAGONFLY_NUM_CORES,
        False,
        1,
        Float32(10.0),
        Float32(1.0),
        20,
        Float32(1e-6),
        Float32(1e-5),
        Float32(1e-5),
    ]
    comptime moe_rows_kernel = glm53_kda_layer_rows_kernel[
        DRAGONFLY_NUM_CORES,
        True,
        8,
        Float32(10.0),
        Float32(2.5),
        20,
        Float32(1e-6),
        Float32(1e-5),
        Float32(1e-5),
    ]
    comptime dense_rows_kernel = glm53_kda_layer_rows_kernel[
        DRAGONFLY_NUM_CORES,
        False,
        1,
        Float32(10.0),
        Float32(1.0),
        20,
        Float32(1e-6),
        Float32(1e-5),
        Float32(1e-5),
    ]
    _ = compile_info_npu[moe_kernel]()
    _ = compile_info_npu[dense_kernel]()
    _ = compile_info_npu[moe_rows_kernel]()
    _ = compile_info_npu[dense_rows_kernel]()
    _ = compile_info_npu[glm53_gemv_rows_kernel[DRAGONFLY_NUM_CORES]]()
    _ = compile_info_npu[glm53_widen_f16_kernel[DRAGONFLY_NUM_CORES]]()
    var moe = KdaLayerScratch(4096, 512, 4, 128, 288, 8, 256, 256, True)
    var dense = KdaLayerScratch(4096, 512, 4, 128, 0, 1, 1536, 0, False)
    if moe.total <= 0 or dense.total <= 0:
        raise Error("an empty scratch arena")
