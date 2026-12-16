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
"""Device time of the one-row decode MoE partial, on one SoC.

Arm A is `glm53_moe_decode_kernel` as the GLM-5.3-Flash DSA layer kernel
instantiates it; arm B adds `overlap_loads`; arm C adds the static widths
and `prefetch_code` too, as `moe.glm53.decode` launches it. The shape is
DeepSeek-V4.1-Flash's TP8 device share (`sqrtsoftplus` router, hidden 5120,
384 MXFP4 experts of 288 rows, MXFP8 shared expert slice of 288, top 6).
The arms alternate in one process; each launch is wrapped in the layer stamps
(built with `-D GLM53_LAYER_STAMP=True`), and its device time is the span
from the first thread's entry to the last thread's exit on the UTIMER every
core shares.

Arm A's first output is checked against `moe_sqrt_softplus_golden.py`. Before
every B and C launch its output and scratch are poisoned, and its output must
equal arm A's bit for bit. After the last round the slot regions and the Moka
plans and traces of every arm go to `TEST_UNDECLARED_OUTPUTS_DIR`
(`moe_overlap_<a|b|c>.slots.bin`, `.plan.json`, `.trace.bin`) for
`python3 -m mtrace`.

Environment: `MOE_BENCH_LAUNCHES` (rounds; default 40, the first 2 are not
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
from builtin_kernels.qaic.glm53.moe_decode import (
    glm53_moe_decode_kernel,
    glm53_moe_rows_per_pass,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES, DRAGONFLY_VTCM_BYTES

from glm53_layer_mtrace import (
    Stage,
    moe_program,
    read_slots,
    write_program_mtrace,
)

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _HIDDEN = 5120
comptime _EXPERTS = 384
comptime _TOP_K = 6
comptime _MOE_DIM = 288
comptime _SHARED_DIM = 288
comptime _TILE_ROWS = 32
comptime _LIMIT = Float32(10.0)
comptime _SCALING = Float32(1.5)
comptime _TOL = 4e-3
comptime _UTIMER_MHZ = 19.2
comptime _WARMUP = 2

comptime F16Ptr = Pointer[Float16, MutUnsafeAnyOrigin]
comptime F32Ptr = Pointer[Float32, MutUnsafeAnyOrigin]
comptime I32Ptr = Pointer[Int32, MutUnsafeAnyOrigin]
comptime U32Ptr = Pointer[UInt32, MutUnsafeAnyOrigin]
comptime U8Ptr = Pointer[UInt8, MutUnsafeAnyOrigin]


def _a_kernel(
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
    rows_per_pass: Int,
    E: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
):
    glm53_stamp_open(tail)
    glm53_moe_decode_kernel[
        DRAGONFLY_NUM_CORES, _TOP_K, _LIMIT, _SCALING, False, True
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
        1,
        rows_per_pass,
        E,
        hidden,
        inter,
        moe_dim,
    )
    glm53_stamp_close()


def _b_kernel[
    op: Bool
](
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
    rows_per_pass: Int,
    E: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
):
    glm53_stamp_open(tail)
    glm53_moe_decode_kernel[
        DRAGONFLY_NUM_CORES,
        _TOP_K,
        _LIMIT,
        _SCALING,
        False,
        True,
        overlap_loads=True,
        static_inter=_SHARED_DIM if op else 0,
        static_moe_dim=_MOE_DIM if op else 0,
        prefetch_code=op,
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
        1,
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


def _write_trace(
    ctx: DeviceContext,
    slots: DeviceBuffer[DType.uint64],
    program: List[Stage],
    name: String,
) raises:
    """Writes the slot region and the Moka plan and trace of the last
    launch."""
    var outputs = getenv("TEST_UNDECLARED_OUTPUTS_DIR", ".")
    var host = List(length=GLM53_TRACE_BYTES, fill=UInt8(0))
    ctx.enqueue_copy(host.unsafe_ptr().unsafe_bitcast[UInt64](), slots)
    ctx.synchronize()
    with open(String(outputs, "/", name, ".slots.bin"), "w") as f:
        f.write_all(host)
    var summary = write_program_mtrace(
        program,
        read_slots(
            host.unsafe_ptr().unsafe_bitcast[UInt64](),
            DRAGONFLY_NUM_CORES,
        ),
        name,
        DRAGONFLY_VTCM_BYTES,
        String(outputs, "/", name, ".plan.json"),
        String(outputs, "/", name, ".trace.bin"),
    )
    print(
        "TRACE ",
        name,
        " kernel_us=",
        summary.span_us,
        " events_dropped=",
        summary.events_dropped,
        sep="",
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


struct _Scratch(Movable):
    """One arm's output and DDR scratch for one row."""

    var out: DeviceBuffer[DType.float16]
    var shared: DeviceBuffer[DType.float16]
    var partials: DeviceBuffer[DType.float16]
    var scores: DeviceBuffer[DType.float32]
    var router_idx: DeviceBuffer[DType.int32]
    var router_weight: DeviceBuffer[DType.float16]
    var esi: DeviceBuffer[DType.uint32]
    var eid: DeviceBuffer[DType.int32]
    var restore: DeviceBuffer[DType.uint32]
    var teo: DeviceBuffer[DType.uint32]
    var expert_in: DeviceBuffer[DType.float16]
    var gu_s: DeviceBuffer[DType.float16]
    var gu_e: DeviceBuffer[DType.float16]

    def __init__(out self, ctx: DeviceContext) raises:
        var n_shared = 2 * ((_SHARED_DIM + _TILE_ROWS - 1) // _TILE_ROWS)
        var n_expert = 2 * ((_MOE_DIM + _TILE_ROWS - 1) // _TILE_ROWS)
        self.out = ctx.enqueue_create_buffer[.float16](_HIDDEN)
        self.shared = ctx.enqueue_create_buffer[.float16](_HIDDEN)
        self.partials = ctx.enqueue_create_buffer[.float16](_TOP_K * _HIDDEN)
        self.scores = ctx.enqueue_create_buffer[.float32](_EXPERTS)
        self.router_idx = ctx.enqueue_create_buffer[.int32](_TOP_K)
        self.router_weight = ctx.enqueue_create_buffer[.float16](_TOP_K)
        self.esi = ctx.enqueue_create_buffer[.uint32](_EXPERTS + 1)
        self.eid = ctx.enqueue_create_buffer[.int32](_EXPERTS)
        self.restore = ctx.enqueue_create_buffer[.uint32](_TOP_K)
        self.teo = ctx.enqueue_create_buffer[.uint32](_TOP_K)
        self.expert_in = ctx.enqueue_create_buffer[.float16](_TOP_K * _HIDDEN)
        self.gu_s = ctx.enqueue_create_buffer[.float16](n_shared * _TILE_ROWS)
        self.gu_e = ctx.enqueue_create_buffer[.float16](
            _TOP_K * n_expert * _TILE_ROWS
        )

    def poison(mut self, ctx: DeviceContext) raises:
        """Fills the output and the fp16 scratch with a value no launch
        writes, so a stage that skips a write shows in the output."""
        ctx.enqueue_memset(self.out, Float16.max)
        ctx.enqueue_memset(self.shared, Float16.max)
        ctx.enqueue_memset(self.partials, Float16.max)
        ctx.enqueue_memset(self.expert_in, Float16.max)
        ctx.enqueue_memset(self.gu_s, Float16.max)
        ctx.enqueue_memset(self.gu_e, Float16.max)


def main() raises:
    comptime assert GLM53_LAYER_STAMP, "build with -D GLM53_LAYER_STAMP=True"
    var launches = Int(getenv("MOE_BENCH_LAUNCHES", "40"))
    Python.add_to_path(_GOLDEN_DIR)
    var np = Python.import_module("numpy")
    var moe = Python.import_module("moe_sqrt_softplus_golden")
    var inputs = moe.make_case(1, 901)
    var rows_per_pass = glm53_moe_rows_per_pass(
        DRAGONFLY_NUM_CORES, _EXPERTS, _TOP_K, _HIDDEN, _SHARED_DIM, _MOE_DIM
    )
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
        var a = _Scratch(ctx)
        var b = _Scratch(ctx)
        var c = _Scratch(ctx)
        var slots = ctx.enqueue_create_buffer[.uint64](GLM53_TRACE_BYTES // 8)
        ctx.synchronize()

        var a_fn = ctx.compile_function[_a_kernel]()
        var b_fn = ctx.compile_function[_b_kernel[False]]()
        var c_fn = ctx.compile_function[_b_kernel[True]]()
        var a_dev = _Stats("A layer kernel config")
        var b_dev = _Stats("B overlap_loads")
        var c_dev = _Stats("C op config")
        var a_wall = _Stats("A host wall")
        var b_wall = _Stats("B host wall")
        var c_wall = _Stats("C host wall")
        var all_ok = True
        for launch in range(launches):
            ctx.enqueue_memset(slots, 0)
            ctx.synchronize()
            var t0 = perf_counter_ns()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                a_fn,
                _p(slots).unsafe_bitcast[UInt8](),
                _p(a.out),
                _p(a.shared),
                _p(a.partials),
                _p(a.scores),
                _p(a.router_idx),
                _p(a.router_weight),
                _p(a.esi),
                _p(a.eid),
                _p(a.restore),
                _p(a.teo),
                _p(a.expert_in),
                _p(a.gu_s),
                _p(a.gu_e),
                _p(x),
                _p(gw),
                _p(bias),
                _p(sg),
                _p(su),
                _p(sd),
                _p(eg),
                _p(eu),
                _p(ed),
                rows_per_pass,
                _EXPERTS,
                _HIDDEN,
                _SHARED_DIM,
                _MOE_DIM,
            )
            ctx.synchronize()
            var t1 = perf_counter_ns()
            var a_us = _span_us(ctx, np, slots)
            if launch == launches - 1:
                _write_trace(ctx, slots, moe_program(), "moe_overlap_a")

            ctx.enqueue_memset(slots, 0)
            b.poison(ctx)
            ctx.synchronize()
            var t2 = perf_counter_ns()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                b_fn,
                _p(slots).unsafe_bitcast[UInt8](),
                _p(b.out),
                _p(b.shared),
                _p(b.partials),
                _p(b.scores),
                _p(b.router_idx),
                _p(b.router_weight),
                _p(b.esi),
                _p(b.eid),
                _p(b.restore),
                _p(b.teo),
                _p(b.expert_in),
                _p(b.gu_s),
                _p(b.gu_e),
                _p(x),
                _p(gw),
                _p(bias),
                _p(sg),
                _p(su),
                _p(sd),
                _p(eg),
                _p(eu),
                _p(ed),
                rows_per_pass,
                _EXPERTS,
                _HIDDEN,
                _SHARED_DIM,
                _MOE_DIM,
            )
            ctx.synchronize()
            var t3 = perf_counter_ns()
            var b_us = _span_us(ctx, np, slots)
            if launch == launches - 1:
                _write_trace(ctx, slots, moe_program(), "moe_overlap_b")

            ctx.enqueue_memset(slots, 0)
            c.poison(ctx)
            ctx.synchronize()
            var t4 = perf_counter_ns()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                c_fn,
                _p(slots).unsafe_bitcast[UInt8](),
                _p(c.out),
                _p(c.shared),
                _p(c.partials),
                _p(c.scores),
                _p(c.router_idx),
                _p(c.router_weight),
                _p(c.esi),
                _p(c.eid),
                _p(c.restore),
                _p(c.teo),
                _p(c.expert_in),
                _p(c.gu_s),
                _p(c.gu_e),
                _p(x),
                _p(gw),
                _p(bias),
                _p(sg),
                _p(su),
                _p(sd),
                _p(eg),
                _p(eu),
                _p(ed),
                rows_per_pass,
                _EXPERTS,
                _HIDDEN,
                _SHARED_DIM,
                _MOE_DIM,
            )
            ctx.synchronize()
            var t5 = perf_counter_ns()
            var c_us = _span_us(ctx, np, slots)
            if launch == launches - 1:
                _write_trace(ctx, slots, moe_program(), "moe_overlap_c")

            var a_out = _host(ctx, np, a.out, _HIDDEN)
            var b_out = _host(ctx, np, b.out, _HIDDEN)
            var c_out = _host(ctx, np, c.out, _HIDDEN)
            if launch == 0:
                var report = moe.grade(
                    inputs,
                    a_out.reshape(Python.list(1, _HIDDEN)),
                    None,
                    "moe overlap A",
                    _TOL,
                )
                all_ok = all_ok and report[0].__bool__()
            var ok = (
                np.array_equal(
                    a_out.view("uint16"), b_out.view("uint16")
                ).__bool__()
                and np.array_equal(
                    a_out.view("uint16"), c_out.view("uint16")
                ).__bool__()
            )
            all_ok = all_ok and ok
            print(
                "LAUNCH ",
                launch,
                " a_us=",
                a_us,
                " b_us=",
                b_us,
                " c_us=",
                c_us,
                " exact=",
                ok,
                sep="",
            )
            if launch < _WARMUP:
                continue
            a_dev.values.append(a_us)
            b_dev.values.append(b_us)
            c_dev.values.append(c_us)
            a_wall.values.append(Float64(Int(t1 - t0)) / 1e3)
            b_wall.values.append(Float64(Int(t3 - t2)) / 1e3)
            c_wall.values.append(Float64(Int(t5 - t4)) / 1e3)
        a_dev.report()
        b_dev.report()
        c_dev.report()
        a_wall.report()
        b_wall.report()
        c_wall.report()
        if not all_ok:
            raise Error(
                "moe overlap: arm B or C differs from arm A or the golden"
            )
