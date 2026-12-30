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
"""Builds `glm53_dsa_layer_kernel` and `glm53_dsa_layer_prefill_kernel` for the
target the build selects (aic100 or aic200), in one module with the separate
decode core's kernels.

The layer op's numerics are checked at TP8 on real weights, against the
separate ops it replaces, by `tests/qaic/test_glm53_layer_op.py`; this file is
the kernels' compile coverage on both targets, which no other test has until a
graph instantiates them. The model's graph holds the layer op's two entries and
`attention.glm53.dsa.decode_core`, so their kernels must offload from one module, and
two kernels around one specialization of the attention body (`copy`) must too.
They did not while the sync counters of the attention pipes and the indexer were
not `._aic_syncpoint` globals: the module splitter keeps all users of a mutable
global in one module, where one kernel id survives, and the offload compiler
fails with `compile offload result missing kernelId`.
"""

from std.bit import log2_floor

from qaic_max import DeviceContext  # extend DeviceContext

from qaic_max.target import compile_info_npu

from builtin_kernels.qaic.glm53.dsa_decode_core import (
    DsaDecodeArgs,
    _max_unit_cores,
    dsa_decode_core_body,
)
from builtin_kernels.qaic.glm53.dsa_layer import (
    DsaLayerScratch,
    glm53_dsa_layer_kernel,
    glm53_dsa_layer_prefill_kernel,
    glm53_dsa_layer_rows_kernel,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


def _decode_core[unit: Int, copy: Int = 0](ctx: DeviceContext) raises:
    """The kernel `dsa_decode_core` compiles for `unit` cores per unit; `copy`
    runs the body once more: a different kernel, the same specialization."""
    var a = DsaDecodeArgs(
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        1.0,
        1.0,
        1.0,
    )
    var scale = Float16(1.0)

    def kernel() {var a, var scale}:
        comptime for _ in range(copy + 1):
            dsa_decode_core_body[
                DRAGONFLY_NUM_CORES,
                8,
                0 if unit == DRAGONFLY_NUM_CORES else unit,
            ](a, scale)

    _ = ctx.compile_closure[type_of(kernel)]()
    _ = kernel


def main() raises:
    comptime kernel = glm53_dsa_layer_kernel[
        DRAGONFLY_NUM_CORES,
        8,
        256,
        256,
        8,
        Float32(10.0),
        Float32(2.5),
        Float32(0.0625),
        20,
        Float32(1e-6),
        Float32(1e-5),
        Float32(1e-6),
        Float32(0.1767767),
        Float32(0.08838835),
    ]
    comptime prefill_kernel = glm53_dsa_layer_prefill_kernel[
        DRAGONFLY_NUM_CORES,
        8,
        256,
        256,
        8,
        Float32(10.0),
        Float32(2.5),
        Float32(0.0625),
        20,
        Float32(1e-6),
        Float32(1e-5),
        Float32(1e-6),
        Float32(0.1767767),
        Float32(0.08838835),
    ]
    comptime rows_kernel = glm53_dsa_layer_rows_kernel[
        DRAGONFLY_NUM_CORES,
        8,
        256,
        256,
        8,
        Float32(10.0),
        Float32(2.5),
        Float32(0.0625),
        20,
        Float32(1e-6),
        Float32(1e-5),
        Float32(1e-6),
        Float32(0.1767767),
        Float32(0.08838835),
    ]
    with DeviceContext.qaic() as ctx:
        comptime for e in range(
            log2_floor(_max_unit_cores(DRAGONFLY_NUM_CORES)) + 1
        ):
            _decode_core[1 << e](ctx)
        _decode_core[1, 1](ctx)
        _ = compile_info_npu[kernel]()
        _ = compile_info_npu[prefill_kernel]()
        _ = compile_info_npu[rows_kernel]()
    var layout = DsaLayerScratch(4096, 2048, 8, 256, 256, 288, 8, 256, 256)
    if layout.total <= 0:
        raise Error("an empty scratch arena")
