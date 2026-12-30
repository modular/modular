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

from std.builtin.dtype import DType


from layout import Coord, Idx, TileTensor, row_major
from linalg.matmul import matmul

from qaic_max import DeviceContext  # extend DeviceContext

# ===-----------------------------------------------------------------------===#
# utils
# ===-----------------------------------------------------------------------===#


def print_separator():
    """Prints a visual separator line for test output formatting."""
    print("=" * 60)


def check_qaic_available() raises -> Bool:
    """Checks if QAIC hardware is available."""
    try:
        var ctx = DeviceContext.qaic(device_id=0)
        _ = ctx
        return True
    except e:
        print("QAIC not available:", e)
        return False


def print_qaic_not_available_message():
    """Prints a helpful message when QAIC hardware is not available."""
    print()
    print_separator()
    print("QAIC hardware not available.")
    print()
    print("This test requires:")
    print("  1. Qualcomm AI 100/200 accelerator hardware")
    print("  2. QAIC runtime library (/opt/qti-aic/)")
    print("  3. Proper driver setup")
    print_separator()


def cpu_matmul_f16(
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[Float16, MutUnsafeAnyOrigin],
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
    N: Int,
) raises:
    """Reference CPU matmul: C = A * B (Float16 in/out, Float32 accumulation).

    Wraps `linalg.matmul` with a Float32 scratch C buffer and an elementwise
    epilogue that casts each tile to Float16 while the accumulator values are
    still hot in cache. The scratch is required when `linalg.matmul` hasn't
    yet been patched to accumulate in a wider type than `c.dtype` internally
    (see KERN-2790) — once that fix lands upstream, this helper can be
    replaced with a direct `matmul(c_f16, a, b)` call.

    Args:
        A: LHS matrix [M, K] in row-major order.
        B: RHS matrix [K, N] in row-major order.
        C: Output matrix [M, N] in row-major order.
        M: Number of output rows.
        K: Common (contraction) dimension.
        N: Number of output columns.
    """
    var C_f32 = List(length=M * N, fill=Float32(0))

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def cast_to_f16_epilogue[
        dtype: DType, width: SIMDLength, *, alignment: Int
    ](coords: Coord, val: SIMD[dtype, width]) {var C, var N}:
        comptime assert (
            coords.rank == 2
        ), "the matmul epilogue contract is rank 2"
        C.unsafe_offset(Int(coords[0]) * N).unsafe_offset(
            Int(coords[1])
        ).unsafe_store[width=width, alignment=alignment](val.cast[.float16]())

    matmul(
        TileTensor(C_f32, row_major(M, N)),
        TileTensor(A, row_major(M, K)),
        TileTensor(B, row_major(K, N)),
        cast_to_f16_epilogue,
    )
