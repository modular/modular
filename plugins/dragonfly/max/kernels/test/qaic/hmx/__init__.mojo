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

"""Shares fixtures and numerical checks for the floating-point HMX reference tests."""

from std.math import abs
from std.memory import MutPointer
from std.testing import assert_true

from layout import Coord, ImmTileTensor, TensorLayout, TileTensor, row_major
from linalg.matmul import matmul
from builtin_kernels.qaic.tile import CROUTON_DEPTH
from qaic_max.target import is_aic200


comptime ACTIVATION_DEEP_BLOCKS = 2

comptime WEIGHT_NORMAL_FILTER_FIELD = 2
comptime WEIGHT_NORMAL_TAPS = 2
comptime WEIGHT_DEEP_FILTER_FIELD = 0
comptime WEIGHT_DEEP_TAPS = 1
comptime WEIGHT_DEEP_OUTPUT_GROUPS = 2


@inline(.always)
def lhs_value(row: Int, channel: Int) -> Float32:
    """Returns an activation exactly representable in FP16 and BF16."""
    return Float32(row % 5 - 2) * 0.125 + Float32(channel % 7 - 3) * 0.0625


@inline(.always)
def rhs_value(channel: Int, column: Int) -> Float32:
    """Returns a weight exactly representable in FP16 and BF16."""
    return Float32(channel % 3 - 1) * 0.125 + Float32(column % 7 - 3) * 0.25


def initialize_float_bias[
    dtype: DType = DType.float16
](bias: MutPointer[UInt32, _, address_space=.shared]):
    """Initializes a target-specific FP16 or BF16 conversion bias in VTCM.

    Parameters:
        dtype: Floating-point format used by the HMX operation.

    Args:
        bias: Shared VTCM buffer with the target-specific bias layout.
    """
    comptime assert (
        dtype == DType.float16 or dtype == DType.bfloat16
    ), "HMX bias initialization supports FP16 or BF16"
    comptime if is_aic200():
        comptime scale_one = (
            UInt32(0x3F80) if dtype == DType.bfloat16 else UInt32(0x3C00)
        )
        for channel in range(CROUTON_DEPTH):
            bias.unsafe_offset(channel)[] = scale_one
            bias.unsafe_offset(channel + CROUTON_DEPTH)[] = UInt32(0)
    else:
        comptime assert dtype == DType.float16, "BF16 bias requires V81"
        for channel in range(CROUTON_DEPTH):
            bias.unsafe_offset(channel)[] = UInt32(64)
            bias.unsafe_offset(channel + CROUTON_DEPTH)[] = UInt32(0)


def assert_close(actual: Float32, expected: Float32, message: String) raises:
    """Checks a floating-point HMX result with mixed relative and absolute tolerance.
    """
    assert_true(
        abs(actual - expected) <= 0.002 * abs(expected) + 0.001, message
    )


def cpu_matmul_f16[
    ALayout: TensorLayout,
    BLayout: TensorLayout,
](
    A: ImmTileTensor[DType.float16, ALayout, _],
    B: ImmTileTensor[DType.float16, BLayout, _],
    C: MutPointer[Float16, _],
    M: Int,
    K: Int,
    N: Int,
) raises:
    """Computes an FP16 matrix product with FP32 accumulation on the CPU.

    Args:
        A: Row-major matrix with shape `(M, K)`.
        B: Row-major matrix with shape `(K, N)`.
        C: Row-major output matrix with shape `(M, N)`.
        M: Number of output rows.
        K: Reduction dimension.
        N: Number of output columns.
    """
    comptime assert A.flat_rank == 2 and B.flat_rank == 2

    var C_f32 = List(length=M * N, fill=Float32(0))

    @inline(.always)
    def cast_to_f16_epilogue[
        dtype: DType, width: SIMDLength, *, alignment: Int
    ](coords: Coord, val: SIMD[dtype, width]) {var C, var N}:
        comptime assert coords.rank == 2, "matmul epilogue requires rank 2"
        C.unsafe_offset(Int(coords[0]) * N).unsafe_offset(
            Int(coords[1])
        ).unsafe_store[width=width, alignment=alignment](val.cast[.float16]())

    matmul(
        TileTensor(C_f32.unsafe_ptr(), row_major(M, N)),
        A,
        B,
        cast_to_f16_epilogue,
    )
