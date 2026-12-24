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
"""Device time of the one-token shifted mHC mapping with its input layernorm,
on one SoC.

Arm A is the two launches the decode graph ran before: the shifted mapping
(`mhc_mapping_shifted_body` on every core) and the RMS norm of `collapsed`
(`rms_norm_impl` on one core, the launch `mo.composite.reduce.rms_norm` makes
for one row). Arm B is the fused launch (`_mhc_shifted_norm_decode`). The
shape is DeepSeek-V4.1-Flash's (4 streams of 5120 fp16, 20 Sinkhorn
iterations). The arms alternate in one process; each launch is wrapped in the
layer stamps (built with `-D GLM53_LAYER_STAMP=True`), and its device time is
the span from the first thread's entry to the last thread's exit on the
UTIMER every core shares. Every B launch must equal arm A bit for bit. The
last B launch's slot region goes to `TEST_UNDECLARED_OUTPUTS_DIR` as
`mhc_fused.slots.npy` (`layer_trace.mojo` documents the layout).

Environment: `MHC_BENCH_LAUNCHES` (pairs; default 40, the first 2 are not
counted).
"""

from std.os import getenv
from std.python import Python, PythonObject
from std.time import perf_counter_ns

from max.gpu.host import DeviceBuffer, DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.glm53.layer_trace import (
    GLM53_LAYER_STAMP,
    GLM53_TRACE_BYTES,
    GLM53_TRACE_MAGIC,
    GLM53_TRACE_SLOT_WORDS,
    glm53_stamp_close,
    glm53_stamp_open,
)
from builtin_kernels.qaic.glm53.mhc import (
    _mhc_shifted_norm_decode,
    mhc_mapping_shifted_body,
)
from builtin_kernels.qaic.rms_norm import rms_norm_impl
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _HIDDEN = 5120
comptime _HC = 4
comptime _ITERS = 20
comptime _HC_EPS = Float32(1e-6)
comptime _RMS_EPS = Float32(1e-20)
comptime _NORM_EPS = Float32(1e-6)
comptime _UTIMER_MHZ = 19.2
comptime _WARMUP = 2

comptime F16Ptr = Pointer[Float16, MutUnsafeAnyOrigin]
comptime F32Ptr = Pointer[Float32, MutUnsafeAnyOrigin]
comptime U8Ptr = Pointer[UInt8, MutUnsafeAnyOrigin]


def _mapping_kernel(
    tail: U8Ptr,
    streams: F16Ptr,
    hc_fn: F16Ptr,
    base: F32Ptr,
    scale: F32Ptr,
    post: F32Ptr,
    comb: F32Ptr,
    collapsed: F16Ptr,
    prev_pre: F32Ptr,
    pre: F32Ptr,
    hidden: Int,
):
    glm53_stamp_open(tail)
    mhc_mapping_shifted_body[
        .float16, .float16, DRAGONFLY_NUM_CORES, _ITERS, _HC_EPS, _RMS_EPS
    ](
        streams,
        hc_fn,
        base,
        scale,
        post,
        comb,
        collapsed,
        prev_pre,
        pre,
        1,
        hidden,
    )
    glm53_stamp_close()


def _norm_kernel(
    tail: U8Ptr, collapsed: F16Ptr, normed: F16Ptr, gamma: F16Ptr, hidden: Int
):
    glm53_stamp_open(tail)
    rms_norm_impl[num_cores=DRAGONFLY_NUM_CORES, multiply_before_cast=False](
        collapsed, normed, gamma, 1, hidden, _NORM_EPS, Float16(0)
    )
    glm53_stamp_close()


def _fused_kernel(
    tail: U8Ptr,
    streams: F16Ptr,
    hc_fn: F16Ptr,
    base: F32Ptr,
    scale: F32Ptr,
    prev_pre: F32Ptr,
    gamma: F16Ptr,
    pre: F32Ptr,
    post: F32Ptr,
    comb: F32Ptr,
    normed: F16Ptr,
    partials: F32Ptr,
    hidden: Int,
):
    glm53_stamp_open(tail)
    _mhc_shifted_norm_decode[
        DRAGONFLY_NUM_CORES, _ITERS, _HC_EPS, _RMS_EPS, _NORM_EPS
    ](
        streams,
        hc_fn,
        base,
        scale,
        prev_pre,
        gamma,
        pre,
        post,
        comb,
        normed,
        partials,
        hidden,
    )
    glm53_stamp_close()


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](Int(py=array.size))
    ctx.enqueue_copy(buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]())
    return buffer^


def _p[
    dtype: DType
](mut buffer: DeviceBuffer[dtype]) -> Pointer[
    Scalar[dtype], MutUnsafeAnyOrigin
]:
    return buffer.unsafe_ptr().as_unsafe_any_origin()


def _host[
    dtype: DType
](
    ctx: DeviceContext, np: PythonObject, buf: DeviceBuffer[dtype], n: Int
) raises -> PythonObject:
    var out = np.empty(Python.list(n), String(dtype))
    ctx.enqueue_copy(out.ctypes.data.unsafe_get_as_pointer[dtype](), buf)
    ctx.synchronize()
    return out


def _span_us(
    ctx: DeviceContext, np: PythonObject, slots: DeviceBuffer[DType.uint64]
) raises -> Float64:
    """First entry to last exit over the stamped threads, in microseconds."""
    var words = _host(ctx, np, slots, GLM53_TRACE_BYTES // 8).reshape(
        Python.list(-1, GLM53_TRACE_SLOT_WORDS)
    )
    var live = np.equal(np.take(words, 4, 1), Int(GLM53_TRACE_MAGIC))
    var entry = np.compress(live, np.take(words, 5, 1))
    var leave = np.compress(live, np.take(words, 6, 1))
    return Float64(py=(leave.max() - entry.min()).astype("float64")) / (
        _UTIMER_MHZ
    )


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
    var launches = Int(getenv("MHC_BENCH_LAUNCHES", "40"))
    Python.add_to_path(_GOLDEN_DIR)
    var np = Python.import_module("numpy")
    var mhc = Python.import_module("mhc_shifted_golden")
    var golden_case = mhc.make_case(1, 3)
    var gamma_host = (
        np.random.default_rng(3).standard_normal(Python.list(_HIDDEN)) * 0.25
        + 1.0
    ).astype("float16")
    with DeviceContext.qaic() as ctx:
        var streams = _to_device[.float16](ctx, golden_case["new_streams_ref"])
        var hc_fn = _to_device[.float16](ctx, golden_case["fn"])
        var base = _to_device[.float32](ctx, golden_case["base"])
        var scale = _to_device[.float32](ctx, golden_case["scale"])
        var prev_pre = _to_device[.float32](ctx, golden_case["prev_pre"])
        var gamma = _to_device[.float16](ctx, gamma_host)
        var a_pre = ctx.enqueue_create_buffer[.float32](_HC)
        var a_post = ctx.enqueue_create_buffer[.float32](_HC)
        var a_comb = ctx.enqueue_create_buffer[.float32](_HC * _HC)
        var a_collapsed = ctx.enqueue_create_buffer[.float16](_HIDDEN)
        var a_normed = ctx.enqueue_create_buffer[.float16](_HIDDEN)
        var b_pre = ctx.enqueue_create_buffer[.float32](_HC)
        var b_post = ctx.enqueue_create_buffer[.float32](_HC)
        var b_comb = ctx.enqueue_create_buffer[.float32](_HC * _HC)
        var b_normed = ctx.enqueue_create_buffer[.float16](_HIDDEN)
        var b_scratch = ctx.enqueue_create_buffer[.float32](_HIDDEN // 2)
        var slots = ctx.enqueue_create_buffer[.uint64](GLM53_TRACE_BYTES // 8)
        ctx.synchronize()

        var mapping = ctx.compile_function[_mapping_kernel]()
        var norm = ctx.compile_function[_norm_kernel]()
        var fused = ctx.compile_function[_fused_kernel]()
        var a_map = _Stats("A mapping (all cores)")
        var a_norm = _Stats("A rms_norm (one core)")
        var a_sum = _Stats("A mapping + rms_norm")
        var a_wall = _Stats("A host wall, two launches")
        var b_dev = _Stats("B fused")
        var b_wall = _Stats("B host wall, one launch")
        var all_ok = True
        for launch in range(launches):
            ctx.enqueue_memset(slots, 0)
            ctx.synchronize()
            var t0 = perf_counter_ns()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                mapping,
                _p(slots).unsafe_bitcast[UInt8](),
                _p(streams),
                _p(hc_fn),
                _p(base),
                _p(scale),
                _p(a_post),
                _p(a_comb),
                _p(a_collapsed),
                _p(prev_pre),
                _p(a_pre),
                _HIDDEN,
            )
            ctx.synchronize()
            var t1 = perf_counter_ns()
            var map_us = _span_us(ctx, np, slots)
            ctx.enqueue_memset(slots, 0)
            ctx.synchronize()
            var t2 = perf_counter_ns()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=1),
                norm,
                _p(slots).unsafe_bitcast[UInt8](),
                _p(a_collapsed),
                _p(a_normed),
                _p(gamma),
                _HIDDEN,
            )
            ctx.synchronize()
            var t3 = perf_counter_ns()
            var norm_us = _span_us(ctx, np, slots)

            ctx.enqueue_memset(slots, 0)
            ctx.enqueue_memset(b_normed, Float16.max)
            ctx.enqueue_memset(b_comb, Float32.max)
            ctx.synchronize()
            var t4 = perf_counter_ns()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                fused,
                _p(slots).unsafe_bitcast[UInt8](),
                _p(streams),
                _p(hc_fn),
                _p(base),
                _p(scale),
                _p(prev_pre),
                _p(gamma),
                _p(b_pre),
                _p(b_post),
                _p(b_comb),
                _p(b_normed),
                _p(b_scratch),
                _HIDDEN,
            )
            ctx.synchronize()
            var t5 = perf_counter_ns()
            var fused_us = _span_us(ctx, np, slots)
            if launch == launches - 1:
                np.save(
                    String(
                        getenv("TEST_UNDECLARED_OUTPUTS_DIR", "."),
                        "/mhc_fused.slots.npy",
                    ),
                    _host(ctx, np, slots, GLM53_TRACE_BYTES // 8),
                )

            var ok = (
                np.array_equal(
                    _host(ctx, np, a_pre, _HC), _host(ctx, np, b_pre, _HC)
                ).__bool__()
                and np.array_equal(
                    _host(ctx, np, a_post, _HC), _host(ctx, np, b_post, _HC)
                ).__bool__()
                and np.array_equal(
                    _host(ctx, np, a_comb, _HC * _HC),
                    _host(ctx, np, b_comb, _HC * _HC),
                ).__bool__()
                and np.array_equal(
                    _host(ctx, np, a_normed, _HIDDEN),
                    _host(ctx, np, b_normed, _HIDDEN),
                ).__bool__()
            )
            all_ok = all_ok and ok
            print(
                "LAUNCH ",
                launch,
                " map_us=",
                map_us,
                " norm_us=",
                norm_us,
                " fused_us=",
                fused_us,
                " exact=",
                ok,
                sep="",
            )
            if launch < _WARMUP:
                continue
            a_map.values.append(map_us)
            a_norm.values.append(norm_us)
            a_sum.values.append(map_us + norm_us)
            a_wall.values.append(Float64(Int(t1 - t0) + Int(t3 - t2)) / 1e3)
            b_dev.values.append(fused_us)
            b_wall.values.append(Float64(Int(t5 - t4)) / 1e3)
        a_map.report()
        a_norm.report()
        a_sum.report()
        b_dev.report()
        a_wall.report()
        b_wall.report()
        if not all_ok:
            raise Error(
                "fused mHC mapping and norm differ from the two launches"
            )
