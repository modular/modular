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
# Host-timed launches of the DeepSeek-V4.1-Flash FFN-side ops on one SoC, at
# the TP8 device shape (hidden 5120, 384 MXFP4 experts with 288-row slices, an
# MXFP8 shared expert slice of 288, top 6): the `sqrtsoftplus` MoE partial as
# `moe.glm53.decode` runs it (1, 4, 8, 24 and 64 rows) and as
# `moe.glm53.prefill` runs it (8, 24, 64, 128 and 1024 rows; the overlap
# gives the crossover), and one shifted mHC step (`write_back` with
# `single_rounding`, then `mapping_shifted`) at 1 and 1024 tokens.
#
# Each case runs once to warm up (and compile), then `_REPS` launches, each
# timed from its enqueue to `synchronize()`; it prints the minimum and the
# mean. The inputs are `moe_sqrt_softplus_golden.py`'s and
# `mhc_shifted_golden.py`'s (correctness is `test_moe_sqrt_softplus_*` and
# `test_mhc_mapping_shifted`).
#
# Run:
#   ./bazelw test --config=local-ai100 --test_output=all \
#     //plugins/dragonfly/max/kernels/test/qaic:bench_moe_sqrt_softplus.mojo.test

from std.python import Python, PythonObject
from std.time import perf_counter_ns

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.mhc import mhc_mapping_shifted, mhc_write_back
from builtin_kernels.qaic.glm53.moe_decode import glm53_moe_decode
from builtin_kernels.qaic.glm53.moe_prefill import (
    MoePrefillScratch,
    glm53_moe_prefill,
)

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _HIDDEN = 5120
comptime _EXPERTS = 384
comptime _TOP_K = 6
comptime _MOE_DIM = 288
comptime _SHARED_DIM = 288
comptime _REPS = 10


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](Int(py=array.size))
    ctx.enqueue_copy(buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]())
    return buffer^


def _report(label: String, times: List[Int]):
    var best = times[0]
    var total = 0
    for t in times:
        best = min(best, t)
        total += t
    print(
        label,
        ": min",
        Float64(best) / 1e3,
        "us, mean",
        Float64(total) / Float64(len(times)) / 1e3,
        "us over",
        len(times),
    )


def _bench_moe(
    ctx: DeviceContext, moe: PythonObject, tokens: Int, prefill: Bool
) raises:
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
    var times = List[Int]()
    for rep in range(_REPS + 1):
        var t0 = perf_counter_ns()
        if prefill:
            glm53_moe_prefill[
                _TOP_K, 10.0, 1.5, sqrt_softplus=True, one_n_tile=True
            ](
                ctx,
                out.unsafe_ptr().as_unsafe_any_origin(),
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
            glm53_moe_decode[_TOP_K, 10.0, 1.5, sqrt_softplus=True](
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
            )
        ctx.synchronize()
        if rep > 0:
            times.append(Int(perf_counter_ns() - t0))
    _report(
        String("moe ", "prefill" if prefill else "decode", " T", tokens),
        times,
    )


def _bench_mhc(ctx: DeviceContext, mhc: PythonObject, tokens: Int) raises:
    var inputs = mhc.make_case(tokens, 3)
    var hidden = Int(py=mhc.HIDDEN)
    var streams = _to_device[.float16](ctx, inputs["streams"])
    var y = _to_device[.float16](ctx, inputs["out"])
    var post_in = _to_device[.float32](ctx, inputs["post"])
    var comb_in = _to_device[.float32](ctx, inputs["comb"])
    var prev_pre = _to_device[.float32](ctx, inputs["prev_pre"])
    var hc_fn = _to_device[.float16](ctx, inputs["fn"])
    var base = _to_device[.float32](ctx, inputs["base"])
    var scale = _to_device[.float32](ctx, inputs["scale"])
    var new_streams = ctx.enqueue_create_buffer[.float16](tokens * 4 * hidden)
    var pre = ctx.enqueue_create_buffer[.float32](tokens * 4)
    var post = ctx.enqueue_create_buffer[.float32](tokens * 4)
    var comb = ctx.enqueue_create_buffer[.float32](tokens * 16)
    var collapsed = ctx.enqueue_create_buffer[.float16](tokens * hidden)
    ctx.synchronize()
    var wb_times = List[Int]()
    var map_times = List[Int]()
    for rep in range(_REPS + 1):
        var t0 = perf_counter_ns()
        mhc_write_back[single_rounding=True](
            streams.unsafe_ptr().as_unsafe_any_origin(),
            y.unsafe_ptr().as_unsafe_any_origin(),
            post_in.unsafe_ptr().as_unsafe_any_origin(),
            comb_in.unsafe_ptr().as_unsafe_any_origin(),
            new_streams.unsafe_ptr().as_unsafe_any_origin(),
            tokens,
            hidden,
            ctx,
        )
        ctx.synchronize()
        var t1 = perf_counter_ns()
        mhc_mapping_shifted[sinkhorn_iters=20, hc_eps=1e-6, rms_norm_eps=1e-20](
            new_streams.unsafe_ptr().as_unsafe_any_origin(),
            hc_fn.unsafe_ptr().as_unsafe_any_origin(),
            base.unsafe_ptr().as_unsafe_any_origin(),
            scale.unsafe_ptr().as_unsafe_any_origin(),
            post.unsafe_ptr().as_unsafe_any_origin(),
            comb.unsafe_ptr().as_unsafe_any_origin(),
            collapsed.unsafe_ptr().as_unsafe_any_origin(),
            prev_pre.unsafe_ptr().as_unsafe_any_origin(),
            pre.unsafe_ptr().as_unsafe_any_origin(),
            tokens,
            hidden,
            ctx,
        )
        ctx.synchronize()
        if rep > 0:
            wb_times.append(Int(t1 - t0))
            map_times.append(Int(perf_counter_ns() - t1))
    _report(String("mhc write_back T", tokens), wb_times)
    _report(String("mhc mapping_shifted T", tokens), map_times)


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var moe = Python.import_module("moe_sqrt_softplus_golden")
    var mhc = Python.import_module("mhc_shifted_golden")
    with DeviceContext.qaic() as ctx:
        for tokens in [1, 4, 8, 24, 64]:
            _bench_moe(ctx, moe, tokens, False)
        for tokens in [8, 24, 64, 128, 1024]:
            _bench_moe(ctx, moe, tokens, True)
        for tokens in [1, 1024]:
            _bench_mhc(ctx, mhc, tokens)
