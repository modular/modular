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
"""Device time of a decode row's RMS norm and MXFP8 GEMV, on one SoC.

Arm A is the two launches the DeepSeek-V4.1-Flash decode graph ran for
q_norm and wq_b: the RMS norm of one row (`rms_norm_impl` on one core, the
launch `mo.composite.reduce.rms_norm` makes for one row) and the MXFP8 GEMV
(`gemv_mxfp8_impl` on every core, `standalone` as `matmul.mxfp8` launches
it). Arm B is the GEMV with the norm on its staged row (`norm_a`), one
launch. The shape is DeepSeek-V4.1-Flash's per SoC
(K = 1280, N = 4096, epsilon 1e-20). The arms alternate in one process; each
launch is wrapped in the layer stamps (built with
`-D GLM53_LAYER_STAMP=True`), and its device time is the span from the first
thread's entry to the last thread's exit on the UTIMER every core shares.
Every B launch must equal arm A bit for bit.

Environment: `QNORM_BENCH_LAUNCHES` (pairs; default 40, the first 2 are not
counted).
"""

from std.math import ceildiv
from std.os import getenv
from std.time import perf_counter_ns

from max.gpu.host import DeviceBuffer, DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.gemv import gemv_no_epilogue
from builtin_kernels.qaic.gemv_mxfp8 import gemv_mxfp8_impl
from builtin_kernels.qaic.glm53.layer_trace import (
    GLM53_LAYER_STAMP,
    GLM53_TRACE_BYTES,
    GLM53_TRACE_MAGIC,
    GLM53_TRACE_SLOT_WORDS,
    glm53_stamp_close,
    glm53_stamp_open,
)
from builtin_kernels.qaic.mxfp8 import MXFP8_NUM_BYTES_PER_CHUNK
from builtin_kernels.qaic.rms_norm import rms_norm_impl
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime _K = 1280
comptime _N = 4096
comptime _EPS = Float32(1e-20)
comptime _UTIMER_MHZ = 19.2
comptime _WARMUP = 2
comptime _GRID_BYTES = ceildiv(_N, 32) * ceildiv(_K, 128) * Int(
    MXFP8_NUM_BYTES_PER_CHUNK
)

comptime F16Ptr = Pointer[Float16, MutUnsafeAnyOrigin]
comptime U8Ptr = Pointer[UInt8, MutUnsafeAnyOrigin]


def _norm_kernel(tail: U8Ptr, a: F16Ptr, normed: F16Ptr, gamma: F16Ptr):
    glm53_stamp_open(tail)
    rms_norm_impl[num_cores=DRAGONFLY_NUM_CORES, multiply_before_cast=False](
        a, normed, gamma, 1, _K, _EPS, Float16(0)
    )
    glm53_stamp_close()


def _gemv_kernel(tail: U8Ptr, c: F16Ptr, normed: F16Ptr, b: U8Ptr):
    glm53_stamp_open(tail)
    gemv_mxfp8_impl[DRAGONFLY_NUM_CORES, standalone=True](
        c, normed, b, _K, _N, gemv_no_epilogue, normed, c
    )
    glm53_stamp_close()


def _fused_kernel(
    tail: U8Ptr, c: F16Ptr, normed: F16Ptr, a: F16Ptr, gamma: F16Ptr, b: U8Ptr
):
    glm53_stamp_open(tail)
    gemv_mxfp8_impl[
        DRAGONFLY_NUM_CORES, standalone=True, norm_a=True, norm_eps=_EPS
    ](c, a, b, _K, _N, gemv_no_epilogue, gamma, normed)
    glm53_stamp_close()


def _p[
    dtype: DType
](mut buffer: DeviceBuffer[dtype]) -> Pointer[
    Scalar[dtype], MutUnsafeAnyOrigin
]:
    return buffer.unsafe_ptr().as_unsafe_any_origin()


def _next(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def _uniform(mut rng: UInt32) -> Float64:
    return Float64(_next(rng) & 0xFFFF) / 65536.0 * 2.0 - 1.0


def _span_us(
    ctx: DeviceContext,
    slots: DeviceBuffer[DType.uint64],
    host: Pointer[UInt64, MutUnsafeAnyOrigin],
) raises -> Float64:
    """First entry to last exit over the stamped threads, in microseconds."""
    ctx.enqueue_copy(host, slots)
    ctx.synchronize()
    var first = UInt64.max
    var last = UInt64(0)
    for s in range(GLM53_TRACE_BYTES // 8 // GLM53_TRACE_SLOT_WORDS):
        var slot = host.unsafe_offset(s * GLM53_TRACE_SLOT_WORDS)
        if slot.unsafe_offset(4)[] != GLM53_TRACE_MAGIC:
            continue
        first = min(first, slot.unsafe_offset(5)[])
        last = max(last, slot.unsafe_offset(6)[])
    return Float64(last - first) / _UTIMER_MHZ


def _same(
    ctx: DeviceContext,
    x: DeviceBuffer[DType.float16],
    y: DeviceBuffer[DType.float16],
    n: Int,
    hx: F16Ptr,
    hy: F16Ptr,
) raises -> Bool:
    ctx.enqueue_copy(hx, x)
    ctx.enqueue_copy(hy, y)
    ctx.synchronize()
    for i in range(n):
        if hx.unsafe_offset(i)[].to_bits() != hy.unsafe_offset(i)[].to_bits():
            return False
    return True


struct _Stats(Movable):
    var name: String
    var values: List[Float64]

    def __init__(out self, name: String):
        self.name = name
        self.values = List[Float64]()

    def report(self):
        var best = self.values[0]
        var sum = 0.0
        for v in self.values:
            best = min(best, v)
            sum += v
        print(
            "BENCH ",
            self.name,
            " min_us=",
            best,
            " mean_us=",
            sum / Float64(len(self.values)),
            " n=",
            len(self.values),
            sep="",
        )


def main() raises:
    comptime assert GLM53_LAYER_STAMP, "build with -D GLM53_LAYER_STAMP=True"
    var launches = Int(getenv("QNORM_BENCH_LAUNCHES", "40"))
    var a_h = List(length=_K, fill=Float16(0))
    var gamma_h = List(length=_K, fill=Float16(0))
    var grid_h = List(length=_GRID_BYTES, fill=UInt8(0))
    var rng = UInt32(0x5EED0005)
    for i in range(_K):
        a_h[i] = Float16(_uniform(rng) * 3.0)
        gamma_h[i] = Float16(1.0 + _uniform(rng) * 0.25)
    for i in range(_GRID_BYTES):
        var byte = UInt8(_next(rng) & 0xFF)
        if i % Int(MXFP8_NUM_BYTES_PER_CHUNK) < 128:
            byte = UInt8(108 + Int(byte) % 16)
        grid_h[i] = byte
    var slots_h = List(length=GLM53_TRACE_BYTES // 8, fill=UInt64(0))
    var hx = List(length=_N, fill=Float16(0))
    var hy = List(length=_N, fill=Float16(0))

    with DeviceContext.qaic() as ctx:
        var a = ctx.enqueue_create_buffer[.float16](_K)
        var gamma = ctx.enqueue_create_buffer[.float16](_K)
        var b = ctx.enqueue_create_buffer[.uint8](_GRID_BYTES)
        var a_normed = ctx.enqueue_create_buffer[.float16](_K)
        var a_c = ctx.enqueue_create_buffer[.float16](_N)
        var b_normed = ctx.enqueue_create_buffer[.float16](_K)
        var b_c = ctx.enqueue_create_buffer[.float16](_N)
        var slots = ctx.enqueue_create_buffer[.uint64](GLM53_TRACE_BYTES // 8)
        ctx.enqueue_copy(a, a_h)
        ctx.enqueue_copy(gamma, gamma_h)
        ctx.enqueue_copy(b, grid_h)
        ctx.synchronize()

        var norm = ctx.compile_function[_norm_kernel]()
        var gemv = ctx.compile_function[_gemv_kernel]()
        var fused = ctx.compile_function[_fused_kernel]()
        var a_norm = _Stats("A rms_norm (one core)")
        var a_gemv = _Stats("A gemv (all cores)")
        var a_sum = _Stats("A rms_norm + gemv")
        var a_wall = _Stats("A host wall, two launches")
        var b_dev = _Stats("B gemv with the norm")
        var b_wall = _Stats("B host wall, one launch")
        var all_ok = True
        var tail = _p(slots).unsafe_bitcast[UInt8]()
        for launch in range(launches):
            ctx.enqueue_memset(slots, 0)
            ctx.synchronize()
            var t0 = perf_counter_ns()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=1),
                norm,
                tail,
                _p(a),
                _p(a_normed),
                _p(gamma),
            )
            ctx.synchronize()
            var t1 = perf_counter_ns()
            var norm_us = _span_us(ctx, slots, slots_h.unsafe_ptr())
            ctx.enqueue_memset(slots, 0)
            ctx.synchronize()
            var t2 = perf_counter_ns()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                gemv,
                tail,
                _p(a_c),
                _p(a_normed),
                _p(b),
            )
            ctx.synchronize()
            var t3 = perf_counter_ns()
            var gemv_us = _span_us(ctx, slots, slots_h.unsafe_ptr())

            ctx.enqueue_memset(slots, 0)
            ctx.enqueue_memset(b_normed, Float16.max)
            ctx.enqueue_memset(b_c, Float16.max)
            ctx.synchronize()
            var t4 = perf_counter_ns()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                fused,
                tail,
                _p(b_c),
                _p(b_normed),
                _p(a),
                _p(gamma),
                _p(b),
            )
            ctx.synchronize()
            var t5 = perf_counter_ns()
            var fused_us = _span_us(ctx, slots, slots_h.unsafe_ptr())

            var ok = _same(
                ctx,
                a_normed,
                b_normed,
                _K,
                hx.unsafe_ptr(),
                hy.unsafe_ptr(),
            ) and _same(
                ctx,
                a_c,
                b_c,
                _N,
                hx.unsafe_ptr(),
                hy.unsafe_ptr(),
            )
            all_ok = all_ok and ok
            print(
                "LAUNCH ",
                launch,
                " norm_us=",
                norm_us,
                " gemv_us=",
                gemv_us,
                " fused_us=",
                fused_us,
                " exact=",
                ok,
                sep="",
            )
            if launch < _WARMUP:
                continue
            a_norm.values.append(norm_us)
            a_gemv.values.append(gemv_us)
            a_sum.values.append(norm_us + gemv_us)
            a_wall.values.append(Float64(Int(t1 - t0) + Int(t3 - t2)) / 1e3)
            b_dev.values.append(fused_us)
            b_wall.values.append(Float64(Int(t5 - t4)) / 1e3)
        a_norm.report()
        a_gemv.report()
        a_sum.report()
        b_dev.report()
        a_wall.report()
        b_wall.report()
        if not all_ok:
            raise Error("the GEMV with the norm differs from the two launches")

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = a_h^
    _ = gamma_h^
    _ = grid_h^
