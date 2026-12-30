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
"""Stage trace of the DeepSeek-V4.1-Flash shifted mHC mapping on one SoC.

Launches `mhc_mapping_shifted_body` as `hyper_connection.glm53.mhc.mapping_shifted`
does for one decode token (hidden 5120, 4 streams, 20 Sinkhorn iterations)
inside a wrapper kernel that opens and closes the stage stamps
(`layer_trace.mojo`). Built with `-D GLM53_LAYER_STAMP=True`, every thread
records the end of the load, mix, epilogue and collapse stages; the default
build records nothing. Each launch's outputs must equal, bit for bit, those of
the library launcher `mhc_mapping_shifted` on the same inputs in the same run.
After the last launch this bench writes into `TEST_UNDECLARED_OUTPUTS_DIR` the
slot region (`mhc_shifted.slots.bin`) and the Moka plan and trace
(`mhc_shifted.plan.json`, `.trace.bin`).

Environment: `MHC_TRACE_LAUNCHES` (launches, the last is traced; default 12).
"""

from std.os import getenv
from std.python import Python, PythonObject
from std.time import perf_counter_ns

from max.gpu.host import DeviceBuffer, DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.glm53.layer_trace import (
    GLM53_LAYER_STAMP,
    GLM53_TRACE_BYTES,
    glm53_stamp_close,
    glm53_stamp_open,
)
from builtin_kernels.qaic.glm53.mhc import (
    mhc_mapping_shifted,
    mhc_mapping_shifted_body,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES, DRAGONFLY_VTCM_BYTES

from glm53_layer_mtrace import mhc_program, read_slots, write_program_mtrace

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _HIDDEN = 5120
comptime _HC = 4
comptime _ITERS = 20
comptime _HC_EPS = Float32(1e-6)
comptime _RMS_EPS = Float32(1e-20)

comptime F16Ptr = Pointer[Float16, MutUnsafeAnyOrigin]
comptime F32Ptr = Pointer[Float32, MutUnsafeAnyOrigin]
comptime U8Ptr = Pointer[UInt8, MutUnsafeAnyOrigin]


def _traced_mhc_kernel(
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
    tokens: Int,
    hidden: Int,
):
    glm53_stamp_open(tail)
    mhc_mapping_shifted_body[
        .float16,
        .float16,
        DRAGONFLY_NUM_CORES,
        _ITERS,
        _HC_EPS,
        _RMS_EPS,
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
        tokens,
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


def main() raises:
    var launches = Int(getenv("MHC_TRACE_LAUNCHES", "12"))
    Python.add_to_path(_GOLDEN_DIR)
    var np = Python.import_module("numpy")
    var mhc = Python.import_module("mhc_shifted_golden")
    var tokens = 1
    var inputs = mhc.make_case(tokens, 3)
    with DeviceContext.qaic() as ctx:
        var streams = _to_device[.float16](ctx, inputs["new_streams_ref"])
        var hc_fn = _to_device[.float16](ctx, inputs["fn"])
        var base = _to_device[.float32](ctx, inputs["base"])
        var scale = _to_device[.float32](ctx, inputs["scale"])
        var prev_pre = _to_device[.float32](ctx, inputs["prev_pre"])
        var post = ctx.enqueue_create_buffer[.float32](tokens * _HC)
        var comb = ctx.enqueue_create_buffer[.float32](tokens * _HC * _HC)
        var collapsed = ctx.enqueue_create_buffer[.float16](tokens * _HIDDEN)
        var pre = ctx.enqueue_create_buffer[.float32](tokens * _HC)
        var ref_post = ctx.enqueue_create_buffer[.float32](tokens * _HC)
        var ref_comb = ctx.enqueue_create_buffer[.float32](tokens * _HC * _HC)
        var ref_collapsed = ctx.enqueue_create_buffer[.float16](
            tokens * _HIDDEN
        )
        var ref_pre = ctx.enqueue_create_buffer[.float32](tokens * _HC)
        var slots = ctx.enqueue_create_buffer[.uint8](GLM53_TRACE_BYTES)
        ctx.synchronize()

        mhc_mapping_shifted[
            sinkhorn_iters=_ITERS, hc_eps=_HC_EPS, rms_norm_eps=_RMS_EPS
        ](
            _p(streams),
            _p(hc_fn),
            _p(base),
            _p(scale),
            _p(ref_post),
            _p(ref_comb),
            _p(ref_collapsed),
            _p(prev_pre),
            _p(ref_pre),
            tokens,
            _HIDDEN,
            ctx,
        )
        ctx.synchronize()
        var want = Python.list(
            _host(ctx, np, ref_collapsed, tokens * _HIDDEN),
            _host(ctx, np, ref_pre, tokens * _HC),
            _host(ctx, np, ref_post, tokens * _HC),
            _host(ctx, np, ref_comb, tokens * _HC * _HC),
        )

        var compiled = ctx.compile_function[_traced_mhc_kernel]()
        var times = List[Int]()
        var all_ok = True
        for launch in range(launches):
            var t0 = perf_counter_ns()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                compiled,
                _p(slots),
                _p(streams),
                _p(hc_fn),
                _p(base),
                _p(scale),
                _p(post),
                _p(comb),
                _p(collapsed),
                _p(prev_pre),
                _p(pre),
                tokens,
                _HIDDEN,
            )
            ctx.synchronize()
            var ns = Int(perf_counter_ns() - t0)
            var got = Python.list(
                _host(ctx, np, collapsed, tokens * _HIDDEN),
                _host(ctx, np, pre, tokens * _HC),
                _host(ctx, np, post, tokens * _HC),
                _host(ctx, np, comb, tokens * _HC * _HC),
            )
            var ok = True
            for i in range(4):
                ok = ok and np.array_equal(got[i], want[i]).__bool__()
            all_ok = all_ok and ok
            print("WALL launch=", launch, " ns=", ns, " exact=", ok, sep="")
            if launch > 0:
                times.append(ns)
        var best = times[0]
        var sum = 0
        for t in times:
            best = min(best, t)
            sum += t
        print(
            "WALL stamped=",
            GLM53_LAYER_STAMP,
            " min_us=",
            Float64(best) / 1e3,
            " mean_us=",
            Float64(sum) / Float64(len(times)) / 1e3,
            " n=",
            len(times),
            sep="",
        )
        if not all_ok:
            raise Error("mhc trace: an output differs from the library launch")

        comptime if GLM53_LAYER_STAMP:
            var outputs = getenv("TEST_UNDECLARED_OUTPUTS_DIR", ".")
            var host = List(length=GLM53_TRACE_BYTES, fill=UInt8(0))
            ctx.enqueue_copy(host, slots)
            ctx.synchronize()
            with open(String(outputs, "/mhc_shifted.slots.bin"), "w") as f:
                f.write_all(host)
            var summary = write_program_mtrace(
                mhc_program(),
                read_slots(
                    host.unsafe_ptr().unsafe_bitcast[UInt64](),
                    DRAGONFLY_NUM_CORES,
                ),
                "mhc_shifted",
                DRAGONFLY_VTCM_BYTES,
                String(outputs, "/mhc_shifted.plan.json"),
                String(outputs, "/mhc_shifted.trace.bin"),
            )
            print(
                "TRACE kernel_us=",
                summary.span_us,
                " clock_hz=",
                summary.clock_hz,
                " events_dropped=",
                summary.events_dropped,
                sep="",
            )
