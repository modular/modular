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
"""Activation ops that use the dragonfly HVX math."""

import extensibility
from extensibility import ElementwiseUnaryOp
from nn.activations import silu
from qaic_std import hvx_math
from qaic_std.target import HVX_VECTOR_SIZE
from std.sys import size_of

from ._device import DRAGONFLY

comptime _F32_LANES = HVX_VECTOR_SIZE // size_of[DType.float32]()


@inline(.always)
def _silu_per_register(x: SIMD) -> type_of(x):
    """Runs `hvx_math.silu` on one HVX register of float32 at a time."""
    comptime assert x.dtype == .float32
    comptime if Int(x.length) == _F32_LANES:
        return hvx_math.silu(x)
    else:
        comptime half = Int(x.length) // 2
        var lo = _silu_per_register(x.slice[half]())
        var hi = _silu_per_register(x.slice[half, offset=half]())
        return rebind[type_of(x)](lo.join(hi))


@extensibility.register("mo.silu", DRAGONFLY)
struct Silu(ElementwiseUnaryOp):
    """Registers `mo.silu` for dragonfly devices.

    The generic `silu` divides in float32, and HVX has no divide, so each lane
    runs a scalar divide. This one takes the reciprocal with Newton steps.
    """

    @staticmethod
    def elementwise[
        dtype: DType,
        width: SIMDLength,
    ](x: SIMD[dtype, width]) -> SIMD[dtype, width]:
        comptime if (
            dtype in (DType.float16, DType.bfloat16, DType.float32)
            and Int(width) % _F32_LANES == 0
        ):
            return _silu_per_register(x.cast[.float32]()).cast[dtype]()
        else:
            return silu(x)
