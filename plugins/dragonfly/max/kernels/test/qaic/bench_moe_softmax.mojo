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
# Wall time of the MoE ops with the softmax router at Mistral Large 4's TP8
# device shape (hidden 6144, 128 experts, top 4, widths 768), next to the
# same launch with the sigmoid router on the same data: the switch's cost.
# Decode op at 1, 8 and 32 rows, prefill bodies at 512 rows; per shape the two
# alternate launch by launch (`_WARMUP` pairs, then `_REPS` timed pairs of
# synchronized launches), min, median and mean of each. Then the prefill
# experts pipelined over the gate and up N tiles (`multi_n`) against the
# per-tile path at 512 and 2048 rows (MOE_PIPE_ROWS, comma separated, sets
# them), alternated the same way. Last, the prefill op's launches at 2048,
# 4096 and 8192 rows (MOE_OP_ROWS), split to fit a core's mapping window.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:bench_moe_softmax.mojo.test

from std.os import getenv
from std.python import Python, PythonObject
from std.time import perf_counter_ns

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.moe_decode import glm53_moe_decode
from builtin_kernels.qaic.glm53.moe_prefill import (
    MoePrefillScratch,
    glm53_moe_prefill,
    glm53_moe_prefill_chunked,
    glm53_moe_prefill_rows_cap,
)

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _HIDDEN = 6144
comptime _EXPERTS = 128
comptime _TOP_K = 4
comptime _MOE_DIM = 768
comptime _SHARED_DIM = 768
comptime _WARMUP = 10
comptime _REPS = 60
comptime _PIPE_REPS = 20
comptime _OP_REPS = 10


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](Int(py=array.size))
    ctx.enqueue_copy(buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]())
    return buffer^


def _launch[
    softmax: Bool, multi_n: Bool = True
](
    ctx: DeviceContext,
    prefill: Bool,
    tokens: Int,
    mut out_d: DeviceBuffer[DType.float16],
    mut scratch: DeviceBuffer[DType.uint8],
    mut x: DeviceBuffer[DType.float16],
    mut gw: DeviceBuffer[DType.float16],
    mut bias: DeviceBuffer[DType.float32],
    mut sg: DeviceBuffer[DType.uint8],
    mut su: DeviceBuffer[DType.uint8],
    mut sd: DeviceBuffer[DType.uint8],
    mut eg: DeviceBuffer[DType.uint8],
    mut eu: DeviceBuffer[DType.uint8],
    mut ed: DeviceBuffer[DType.uint8],
) raises -> Int:
    """One synchronized launch; returns its wall time in ns."""
    var t0 = perf_counter_ns()
    if prefill:
        glm53_moe_prefill[
            _TOP_K, 65504.0, 1.0, softmax=softmax, multi_n=multi_n
        ](
            ctx,
            out_d.unsafe_ptr().as_unsafe_any_origin(),
            scratch.unsafe_ptr().as_unsafe_any_origin(),
            x.unsafe_ptr().as_unsafe_any_origin(),
            gw.unsafe_ptr().as_unsafe_any_origin(),
            bias.unsafe_ptr().as_unsafe_any_origin(),
            sg.unsafe_ptr().as_unsafe_any_origin(),
            su.unsafe_ptr().as_unsafe_any_origin(),
            sd.unsafe_ptr().as_unsafe_any_origin(),
            eg.unsafe_ptr().as_unsafe_any_origin(),
            eu.unsafe_ptr().as_unsafe_any_origin(),
            ed.unsafe_ptr().as_unsafe_any_origin(),
            tokens,
            _EXPERTS,
            _HIDDEN,
            _SHARED_DIM,
            _MOE_DIM,
        )
    else:
        glm53_moe_decode[_TOP_K, 65504.0, 1.0, softmax=softmax](
            ctx,
            out_d.unsafe_ptr().as_unsafe_any_origin(),
            x.unsafe_ptr().as_unsafe_any_origin(),
            gw.unsafe_ptr().as_unsafe_any_origin(),
            bias.unsafe_ptr().as_unsafe_any_origin(),
            sg.unsafe_ptr().as_unsafe_any_origin(),
            su.unsafe_ptr().as_unsafe_any_origin(),
            sd.unsafe_ptr().as_unsafe_any_origin(),
            eg.unsafe_ptr().as_unsafe_any_origin(),
            eu.unsafe_ptr().as_unsafe_any_origin(),
            ed.unsafe_ptr().as_unsafe_any_origin(),
            tokens,
            _EXPERTS,
            _HIDDEN,
            _SHARED_DIM,
            _MOE_DIM,
        )
    ctx.synchronize()
    return Int(perf_counter_ns() - t0)


def _stats(label: String, mut times: List[Int]):
    sort(times)
    var total = 0
    for t in times:
        total += t
    print(
        "  ",
        label,
        ": min ",
        Float64(times[0]) / 1e3,
        " us, median ",
        Float64(times[len(times) // 2]) / 1e3,
        " us, mean ",
        Float64(total) / Float64(len(times)) / 1e3,
        " us",
    )


def _bench(
    ctx: DeviceContext, moe: PythonObject, tokens: Int, prefill: Bool
) raises:
    """Softmax and sigmoid launches alternated on the same data, so a drift
    of the machine falls on both alike."""
    var inputs = moe.make_case(tokens, 1)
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
    var scratch = ctx.enqueue_create_buffer[.uint8](
        MoePrefillScratch(
            tokens, _EXPERTS, _TOP_K, _HIDDEN, _SHARED_DIM, _MOE_DIM
        ).total
    )
    ctx.synchronize()
    var soft = List[Int]()
    var sig = List[Int]()
    for rep in range(_WARMUP + _REPS):
        var a = _launch[True](
            ctx,
            prefill,
            tokens,
            out,
            scratch,
            x,
            gw,
            bias,
            sg,
            su,
            sd,
            eg,
            eu,
            ed,
        )
        var b = _launch[False](
            ctx,
            prefill,
            tokens,
            out,
            scratch,
            x,
            gw,
            bias,
            sg,
            su,
            sd,
            eg,
            eu,
            ed,
        )
        if rep >= _WARMUP:
            soft.append(a)
            sig.append(b)
    var kind = String("prefill" if prefill else "decode", " T=", tokens)
    _stats(kind + " softmax", soft)
    _stats(kind + " sigmoid", sig)


def _bench_pipe(ctx: DeviceContext, moe: PythonObject, tokens: Int) raises:
    """The prefill experts pipelined over the gate and up N tiles
    (`multi_n`) against the per-tile path, alternated on the same data."""
    var inputs = moe.make_case(tokens, 1)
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
    var scratch = ctx.enqueue_create_buffer[.uint8](
        MoePrefillScratch(
            tokens, _EXPERTS, _TOP_K, _HIDDEN, _SHARED_DIM, _MOE_DIM
        ).total
    )
    ctx.synchronize()
    var piped = List[Int]()
    var plain = List[Int]()
    for rep in range(_WARMUP + _PIPE_REPS):
        var a = _launch[True, True](
            ctx, True, tokens, out, scratch, x, gw, bias, sg, su, sd, eg, eu, ed
        )
        var b = _launch[True, False](
            ctx, True, tokens, out, scratch, x, gw, bias, sg, su, sd, eg, eu, ed
        )
        if rep >= _WARMUP:
            piped.append(a)
            plain.append(b)
    var kind = String("prefill T=", tokens)
    _stats(kind + " pipelined (multi_n)", piped)
    _stats(kind + " per-tile", plain)


def _bench_op(ctx: DeviceContext, moe: PythonObject, tokens: Int) raises:
    """`moe.glm53.prefill`'s launches (`glm53_moe_prefill_chunked`) over
    `tokens` rows, split to fit a core's mapping window."""
    var inputs = moe.make_case(tokens, 1)
    var weight_bytes = 0
    for name in [
        "gate_weight",
        "bias",
        "shared_gate",
        "shared_up",
        "shared_down",
        "experts_gate",
        "experts_up",
        "experts_down",
    ]:
        weight_bytes += Int(py=inputs[name].nbytes)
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
    ctx.synchronize()
    var cap = glm53_moe_prefill_rows_cap(
        _EXPERTS,
        _TOP_K,
        _HIDDEN,
        _SHARED_DIM,
        _MOE_DIM,
        2 * tokens * _HIDDEN * 2 + weight_bytes,
    )
    var times = List[Int]()
    for rep in range(_WARMUP + _OP_REPS):
        var t0 = perf_counter_ns()
        glm53_moe_prefill_chunked[
            _TOP_K, 65504.0, 1.0, softmax=True, multi_n=True
        ](
            ctx,
            out.unsafe_ptr().as_unsafe_any_origin(),
            x.unsafe_ptr().as_unsafe_any_origin(),
            gw.unsafe_ptr().as_unsafe_any_origin(),
            bias.unsafe_ptr().as_unsafe_any_origin(),
            sg.unsafe_ptr().as_unsafe_any_origin(),
            su.unsafe_ptr().as_unsafe_any_origin(),
            sd.unsafe_ptr().as_unsafe_any_origin(),
            eg.unsafe_ptr().as_unsafe_any_origin(),
            eu.unsafe_ptr().as_unsafe_any_origin(),
            ed.unsafe_ptr().as_unsafe_any_origin(),
            tokens,
            _EXPERTS,
            _HIDDEN,
            _SHARED_DIM,
            _MOE_DIM,
            weight_bytes,
        )
        ctx.synchronize()
        if rep >= _WARMUP:
            times.append(Int(perf_counter_ns() - t0))
    var chunks = (tokens + cap - 1) // cap
    _stats(String("prefill op T=", tokens, " (", chunks, " launches)"), times)
    sort(times)
    print(
        "     ",
        Float64(times[len(times) // 2]) / 1e3 / Float64(tokens),
        " us per row (median)",
    )


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var moe = Python.import_module("ml4_moe_softmax_golden")
    print("moe softmax router (hidden 6144, 128 experts, top 4, widths 768):")
    with DeviceContext.qaic() as ctx:
        for tokens in [1, 8, 32]:
            _bench(ctx, moe, tokens, False)
        _bench(ctx, moe, 512, True)
        print("prefill experts at width 768, pipelined vs per tile:")
        for part in getenv("MOE_PIPE_ROWS", "512,2048").split(","):
            if String(part):
                _bench_pipe(ctx, moe, Int(String(part)))
        print("prefill op, split to fit the mapping window:")
        for part in getenv("MOE_OP_ROWS", "2048,4096,8192").split(","):
            if String(part):
                _bench_op(ctx, moe, Int(String(part)))
