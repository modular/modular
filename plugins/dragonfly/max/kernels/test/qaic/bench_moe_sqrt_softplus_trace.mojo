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
"""Stage trace of the DeepSeek-V4.1-Flash decode MoE partial on one SoC.

Launches `glm53_moe_decode_kernel` as `moe.glm53.decode` does (`sqrtsoftplus`
router, router rows read from DDR, one token) at the TP8 device shape (hidden
5120, 384 MXFP4 experts of 288 rows, MXFP8 shared expert slice of 288, top 6)
inside a wrapper kernel that opens and closes the stage stamps
(`layer_trace.mojo`). Built with `-D GLM53_LAYER_STAMP=True`, every thread
records the end of each MoE stage and barrier; the default build records
nothing and gives the unstamped host time. Each launch is checked against
`moe_sqrt_softplus_golden.py` before its time counts. After the last launch
this bench writes into `TEST_UNDECLARED_OUTPUTS_DIR` the slot region
(`moe_sqrt_softplus.slots.bin`) and the Moka plan and trace
(`moe_sqrt_softplus.plan.json`, `.trace.bin`) for `python3 -m mtrace`.

Environment: `MOE_TRACE_LAUNCHES` (launches, the last is traced; default 12).
"""

from std.builtin.sort import sort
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
from builtin_kernels.qaic.glm53.moe_decode import (
    glm53_moe_decode_kernel,
    glm53_moe_rows_per_pass,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES, DRAGONFLY_VTCM_BYTES

from glm53_layer_mtrace import moe_program, read_slots, write_program_mtrace

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _HIDDEN = 5120
comptime _EXPERTS = 384
comptime _TOP_K = 6
comptime _MOE_DIM = 288
comptime _SHARED_DIM = 288
comptime _TILE_ROWS = 32
comptime _TOL = 4e-3

comptime F16Ptr = Pointer[Float16, MutUnsafeAnyOrigin]
comptime F32Ptr = Pointer[Float32, MutUnsafeAnyOrigin]
comptime I32Ptr = Pointer[Int32, MutUnsafeAnyOrigin]
comptime U32Ptr = Pointer[UInt32, MutUnsafeAnyOrigin]
comptime U8Ptr = Pointer[UInt8, MutUnsafeAnyOrigin]


def _traced_moe_kernel(
    tail: U8Ptr,
    output: F16Ptr,
    shared: F16Ptr,
    partials: F16Ptr,
    scores: F32Ptr,
    router_idx: I32Ptr,
    router_weight: F16Ptr,
    expert_start_indices: U32Ptr,
    expert_ids: I32Ptr,
    restore_token_order: U32Ptr,
    token_expert_order: U32Ptr,
    expert_in: F16Ptr,
    gu_s: F16Ptr,
    gu_e: F16Ptr,
    x: F16Ptr,
    router_w: F16Ptr,
    bias: F32Ptr,
    W_sg: U8Ptr,
    W_su: U8Ptr,
    W_sd: U8Ptr,
    W_eg: U8Ptr,
    W_eu: U8Ptr,
    W_ed: U8Ptr,
    num_rows: Int,
    rows_per_pass: Int,
    E: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
):
    glm53_stamp_open(tail)
    glm53_moe_decode_kernel[
        DRAGONFLY_NUM_CORES, _TOP_K, 10.0, 1.5, False, True
    ](
        output,
        shared,
        partials,
        scores,
        router_idx,
        router_weight,
        expert_start_indices,
        expert_ids,
        restore_token_order,
        token_expert_order,
        expert_in,
        gu_s,
        gu_e,
        x,
        router_w,
        bias,
        W_sg,
        W_su,
        W_sd,
        W_eg,
        W_eu,
        W_ed,
        num_rows,
        rows_per_pass,
        E,
        hidden,
        inter,
        moe_dim,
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


def _round_up(x: Int, m: Int) -> Int:
    return (x + m - 1) // m * m


def main() raises:
    var launches = Int(getenv("MOE_TRACE_LAUNCHES", "12"))
    Python.add_to_path(_GOLDEN_DIR)
    var np = Python.import_module("numpy")
    var moe = Python.import_module("moe_sqrt_softplus_golden")
    var tokens = 1
    var inputs = moe.make_case(tokens, 901)
    var rows_per_pass = glm53_moe_rows_per_pass(
        DRAGONFLY_NUM_CORES, _EXPERTS, _TOP_K, _HIDDEN, _SHARED_DIM, _MOE_DIM
    )
    var total = tokens * _TOP_K
    var n_shared = 2 * _round_up(_SHARED_DIM, _TILE_ROWS)
    var n_expert = 2 * _round_up(_MOE_DIM, _TILE_ROWS)
    with DeviceContext.qaic() as ctx:
        var x = _to_device[.float16](ctx, inputs["x"])
        var gw = _to_device[.float16](ctx, inputs["gate_weight"])
        var bias = _to_device[.float32](ctx, inputs["bias"])
        var sg = _to_device[.uint8](ctx, inputs["shared_gate"])
        var su = _to_device[.uint8](ctx, inputs["shared_up"])
        var sd = _to_device[.uint8](ctx, inputs["shared_down"])
        var eg = _to_device[.uint8](ctx, inputs["experts_gate"])
        var eu = _to_device[.uint8](ctx, inputs["experts_up"])
        var ed = _to_device[.uint8](ctx, inputs["experts_down"])
        var out = ctx.enqueue_create_buffer[.float16](tokens * _HIDDEN)
        var shared = ctx.enqueue_create_buffer[.float16](tokens * _HIDDEN)
        var partials = ctx.enqueue_create_buffer[.float16](total * _HIDDEN)
        var scores = ctx.enqueue_create_buffer[.float32](tokens * _EXPERTS)
        var router_idx = ctx.enqueue_create_buffer[.int32](total)
        var router_weight = ctx.enqueue_create_buffer[.float16](total)
        var esi = ctx.enqueue_create_buffer[.uint32](_EXPERTS + 1)
        var eid = ctx.enqueue_create_buffer[.int32](_EXPERTS)
        var restore = ctx.enqueue_create_buffer[.uint32](total)
        var teo = ctx.enqueue_create_buffer[.uint32](total)
        var expert_in = ctx.enqueue_create_buffer[.float16](total * _HIDDEN)
        var gu_s = ctx.enqueue_create_buffer[.float16](tokens * n_shared)
        var gu_e = ctx.enqueue_create_buffer[.float16](total * n_expert)
        var slots = ctx.enqueue_create_buffer[.uint8](GLM53_TRACE_BYTES)
        ctx.synchronize()

        var compiled = ctx.compile_function[_traced_moe_kernel]()
        var got = np.empty(Python.list(tokens, _HIDDEN), "float16")
        var times = List[Int]()
        var all_ok = True
        for launch in range(launches):
            var t0 = perf_counter_ns()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                compiled,
                _p(slots),
                _p(out),
                _p(shared),
                _p(partials),
                _p(scores),
                _p(router_idx),
                _p(router_weight),
                _p(esi),
                _p(eid),
                _p(restore),
                _p(teo),
                _p(expert_in),
                _p(gu_s),
                _p(gu_e),
                _p(x),
                _p(gw),
                _p(bias),
                _p(sg),
                _p(su),
                _p(sd),
                _p(eg),
                _p(eu),
                _p(ed),
                tokens,
                rows_per_pass,
                _EXPERTS,
                _HIDDEN,
                _SHARED_DIM,
                _MOE_DIM,
            )
            ctx.synchronize()
            var ns = Int(perf_counter_ns() - t0)
            ctx.enqueue_copy(
                got.ctypes.data.unsafe_get_as_pointer[.float16](), out
            )
            ctx.synchronize()
            var report = moe.grade(
                inputs, got, None, String("moe trace launch ", launch), _TOL
            )
            var ok = report[0].__bool__()
            all_ok = all_ok and ok
            print("WALL launch=", launch, " ns=", ns, " ok=", ok, sep="")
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
            raise Error("moe trace: an output failed the golden check")

        comptime if GLM53_LAYER_STAMP:
            var outputs = getenv("TEST_UNDECLARED_OUTPUTS_DIR", ".")
            var host = List(length=GLM53_TRACE_BYTES, fill=UInt8(0))
            ctx.enqueue_copy(host, slots)
            ctx.synchronize()
            with open(
                String(outputs, "/moe_sqrt_softplus.slots.bin"), "w"
            ) as f:
                f.write_all(host)
            var summary = write_program_mtrace(
                moe_program(),
                read_slots(
                    host.unsafe_ptr().unsafe_bitcast[UInt64](),
                    DRAGONFLY_NUM_CORES,
                ),
                "moe_sqrt_softplus",
                DRAGONFLY_VTCM_BYTES,
                String(outputs, "/moe_sqrt_softplus.plan.json"),
                String(outputs, "/moe_sqrt_softplus.trace.bin"),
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
