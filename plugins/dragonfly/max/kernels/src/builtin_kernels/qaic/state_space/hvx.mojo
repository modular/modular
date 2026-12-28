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
"""HVX conversions and DMA helpers shared by the Gated DeltaNet kernels."""

from std.bit import count_leading_zeros
from std.memory import bitcast
from std.sys import simd_width_of
from std.sys.intrinsics import llvm_intrinsic

from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_max.target import dma_thread_id, num_hvx_threads

from qaic_max.dma import DMAOps


comptime F32_LANES: Int = simd_width_of[
    DType.float32, target=default_qaic_accelerator()
]()
"""Lanes of one fp32 HVX vector, the width the kernels accumulate at."""

comptime DMA_THREAD: UInt32 = UInt32(dma_thread_id())
comptime COMPUTE_THREADS: Int = num_hvx_threads()


def vector_lanes[dtype: DType]() -> Int:
    """Returns the lanes of one HVX vector of `dtype`.

    32 for fp32, 64 for fp16 and bf16.
    """
    comptime lanes = simd_width_of[dtype, target=default_qaic_accelerator()]()
    comptime assert (
        lanes % F32_LANES == 0
    ), "Gated DeltaNet on Dragonfly: dtype must be at least as narrow as fp32"
    return lanes


@always_inline
def to_f32[
    dtype: DType, width: Int, //
](v: SIMD[dtype, width]) -> SIMD[DType.float32, width]:
    """Widens to fp32 exactly, the 16-bit types in integer arithmetic.

    HVX has no bf16 conversion, and its fp16 one rounds through qf32 and can
    land off the exact value.
    """
    comptime if dtype == DType.bfloat16:
        return bitcast[DType.float32, width](
            SIMD[DType.uint16, width](0).interleave(v.to_bits[DType.uint16]())
        )
    elif dtype == DType.float16:
        comptime U = SIMD[DType.uint32, width]
        var h = v.to_bits().cast[DType.uint32]()
        var sign = (h & 0x8000) << 16
        var exp = (h >> 10) & 0x1F
        var man = h & 0x3FF
        var normal = ((exp + 112) << 23) | (man << 13)
        var special = U(0x7F800000) | (man << 13)
        # A subnormal is man * 2^-24; its leading one moves to the implicit
        # bit, at fp32 exponent msb + 103.
        var msb = U(31) - count_leading_zeros(man)
        var sub = ((msb + 103) << 23) | ((man << (U(23) - msb)) & 0x7FFFFF)
        var bits = exp.eq(0).select(
            man.eq(0).select(U(0), sub), exp.eq(0x1F).select(special, normal)
        )
        return bitcast[DType.float32, width](sign | bits)
    else:
        return v.cast[DType.float32]()


@always_inline
def from_f32[
    dtype: DType, width: Int
](v: SIMD[DType.float32, width]) -> SIMD[dtype, width]:
    """Rounds fp32 to `dtype`, to nearest even; bf16 in integer arithmetic."""
    comptime if dtype == DType.bfloat16:
        comptime U = SIMD[DType.uint32, width]
        var bits = bitcast[DType.uint32, width](v)
        var rounded = bits + (0x7FFF + ((bits >> 16) & 1))
        var is_nan = (bits & 0x7FFFFFFF).gt(U(0x7F800000))
        var kept = is_nan.select(U(0x7FC00000), rounded)
        var _low, high = bitcast[DType.uint16, 2 * width](kept).deinterleave()
        return bitcast[dtype, width](rebind[SIMD[DType.uint16, width]](high))
    else:
        return v.cast[dtype]()


@always_inline
def splat_f32(x: Float32) -> SIMD[DType.float32, F32_LANES]:
    """Broadcasts `x` across one fp32 vector.

    `SIMD`'s splat constructor builds the vector a lane at a time on HVX, so
    the broadcast instruction is named directly.
    """
    return bitcast[DType.float32, F32_LANES](
        llvm_intrinsic[
            "llvm.hexagon.V6.lvsplatw.128B",
            SIMD[DType.int32, F32_LANES],
            has_side_effect=False,
        ](bitcast[DType.int32, 1](x))
    )


@always_inline
def dma_copy(
    thread_id: UInt32,
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    size_bytes: Int,
):
    """Copies `size_bytes` contiguous bytes and waits for the copy."""
    if size_bytes > 0:
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(thread_id, src, size_bytes, dst, 0)
        )
