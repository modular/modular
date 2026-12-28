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
# `rms_norm_matmul_mxfp8` (the `matmul.mxfp8_rms_norm` op) on one SoC against
# the two launches it replaces, `rms_norm` (no weight offset, rounded before
# the weight) and then `matmul[b_mxfp8=True]`: `normed` and `c` must be equal
# bit for bit. `normed` is also checked against a float64 norm.
#
# Cases: DeepSeek-V4.1-Flash's q_norm and wq_b per SoC (K = 1280, N = 4096,
# epsilon 1e-20) at M = 1, launched 8 times over poisoned outputs; a ragged
# K = 96, N = 150 at M = 1; and M = 4 (the GEMV band) and M = 40 (the tiled
# backend), which take the two launches.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_matmul_mxfp8_rms_norm.mojo.test

from std.math import ceildiv, sqrt

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.matmul.adapter import (
    matmul as dragonfly_matmul,
    rms_norm_matmul_mxfp8,
)
from builtin_kernels.qaic.mxfp8 import MXFP8_NUM_BYTES_PER_CHUNK
from builtin_kernels.qaic.rms_norm import rms_norm
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime F16Ptr = Pointer[Float16, MutUnsafeAnyOrigin]
# A chunk is 128 E8M0 scale bytes, then 4096 E4M3 codes.
comptime _SCALES_PER_CHUNK = 128
comptime _CHUNK_K = 128
comptime _TILE_ROWS = 32


def _next(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def _uniform(mut rng: UInt32) -> Float64:
    return Float64(_next(rng) & 0xFFFF) / 65536.0 * 2.0 - 1.0


def _p[
    dtype: DType
](mut buffer: DeviceBuffer[dtype]) -> Pointer[
    Scalar[dtype], MutUnsafeAnyOrigin
]:
    return buffer.unsafe_ptr().as_unsafe_any_origin()


def _same_bits(a: F16Ptr, b: F16Ptr, n: Int) -> Int:
    """Index of the first element whose bits differ, or -1."""
    for i in range(n):
        if a.unsafe_offset(i)[].to_bits() != b.unsafe_offset(i)[].to_bits():
            return i
    return -1


def _case[
    eps: Float32
](label: String, m: Int, k: Int, n: Int, repeats: Int, seed: UInt32) raises:
    var grid_bytes = (
        ceildiv(n, _TILE_ROWS)
        * ceildiv(k, _CHUNK_K)
        * Int(MXFP8_NUM_BYTES_PER_CHUNK)
    )
    var a = List(length=m * k, fill=Float16(0))
    var gamma = List(length=k, fill=Float16(0))
    var grid = List(length=grid_bytes, fill=UInt8(0))
    var rng = seed
    for i in range(m * k):
        a[i] = Float16(_uniform(rng) * 3.0)
    for i in range(k):
        gamma[i] = Float16(1.0 + _uniform(rng) * 0.25)
    for i in range(grid_bytes):
        var byte = UInt8(_next(rng) & 0xFF)
        if i % Int(MXFP8_NUM_BYTES_PER_CHUNK) < _SCALES_PER_CHUNK:
            # Scale bytes inside the codec's valid range.
            byte = UInt8(108 + Int(byte) % 16)
        grid[i] = byte

    var ref_normed = List(length=m * k, fill=Float16(0))
    var ref_c = List(length=m * n, fill=Float16(0))
    var got_normed = List(length=m * k, fill=Float16(0))
    var got_c = List(length=m * n, fill=Float16(0))

    with DeviceContext.qaic() as ctx:
        var a_d = ctx.enqueue_create_buffer[.float16](m * k)
        var gamma_d = ctx.enqueue_create_buffer[.float16](k)
        var b_d = ctx.enqueue_create_buffer[.uint8](grid_bytes)
        var ref_normed_d = ctx.enqueue_create_buffer[.float16](m * k)
        var ref_c_d = ctx.enqueue_create_buffer[.float16](m * n)
        var normed_d = ctx.enqueue_create_buffer[.float16](m * k)
        var c_d = ctx.enqueue_create_buffer[.float16](m * n)
        ctx.enqueue_copy(a_d, a)
        ctx.enqueue_copy(gamma_d, gamma)
        ctx.enqueue_copy(b_d, grid)
        rms_norm[num_cores=DRAGONFLY_NUM_CORES, multiply_before_cast=False](
            _p(a_d),
            _p(ref_normed_d),
            _p(gamma_d),
            m,
            k,
            eps,
            Float16(0),
            ctx,
        )
        dragonfly_matmul[
            num_cores=DRAGONFLY_NUM_CORES,
            tile_mode=1,
            b_transposed=True,
            b_mxfp8=True,
        ](
            _p(ref_c_d),
            _p(ref_normed_d),
            _p(b_d).unsafe_bitcast[Float16](),
            Int32(m),
            Int32(k),
            Int32(n),
            ctx,
        )
        ctx.enqueue_copy(ref_normed, ref_normed_d)
        ctx.enqueue_copy(ref_c, ref_c_d)
        ctx.synchronize()

        for r in range(repeats):
            ctx.enqueue_memset(normed_d, Float16.max)
            ctx.enqueue_memset(c_d, Float16.max)
            rms_norm_matmul_mxfp8[num_cores=DRAGONFLY_NUM_CORES, norm_eps=eps](
                _p(c_d),
                _p(normed_d),
                _p(a_d),
                _p(gamma_d),
                _p(b_d),
                m,
                k,
                n,
                ctx,
            )
            ctx.enqueue_copy(got_normed, normed_d)
            ctx.enqueue_copy(got_c, c_d)
            ctx.synchronize()
            var bad_normed = _same_bits(
                got_normed.unsafe_ptr(),
                ref_normed.unsafe_ptr(),
                m * k,
            )
            var bad_c = _same_bits(
                got_c.unsafe_ptr(),
                ref_c.unsafe_ptr(),
                m * n,
            )
            if bad_normed >= 0 or bad_c >= 0:
                raise Error(
                    label,
                    ": launch ",
                    r,
                    " differs from the two launches (normed at ",
                    bad_normed,
                    ", c at ",
                    bad_c,
                    ")",
                )

    # Both arms run one norm body, so check it against float64 as well.
    var max_ulp_err: Float64 = 0
    for row in range(m):
        var sum_sq: Float64 = 0
        for i in range(k):
            var x = Float64(a[row * k + i])
            sum_sq += x * x
        var inv_rms = 1.0 / sqrt(sum_sq / Float64(k) + Float64(eps))
        for i in range(k):
            var want = Float64(a[row * k + i]) * inv_rms * Float64(gamma[i])
            var err = abs(Float64(ref_normed[row * k + i]) - want)
            # One fp16 ULP at `want`, floored at the subnormal step.
            var ulp = max(abs(want) / 1024.0, 6.0e-8)
            max_ulp_err = max(max_ulp_err, err / ulp)
    print(
        label,
        " M=",
        m,
        " K=",
        k,
        " N=",
        n,
        " bit-identical x",
        repeats,
        ", normed max err vs float64 = ",
        max_ulp_err,
        " ulp",
        sep="",
    )
    # Two roundings: the normed value, then its product with gamma.
    if max_ulp_err > 2.0:
        raise Error(label, ": normed row is off the float64 norm")

    # This list's last use is an async copy; keep it alive past the sync.
    _ = grid^


def main() raises:
    _case[1e-20]("dsv41 q_norm + wq_b", 1, 1280, 4096, 8, 0x5EED0001)
    _case[1e-6]("ragged tails", 1, 96, 150, 2, 0x5EED0002)
    _case[1e-20]("band, two launches", 4, 1280, 4096, 1, 0x5EED0003)
    _case[1e-20]("tiled, two launches", 40, 1280, 4096, 1, 0x5EED0004)
