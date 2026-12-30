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
# `absorb_q_body` and `absorb_o_body` (`glm53/absorb.mojo`) on one SoC against
# a float64 numpy golden, at one TP8 DSA layer's shape (8 heads, qk 256,
# v 256, latent 512, `kv_b` fp16 `[heads * 512, 512]`) and at 16 heads: the
# two products of the absorbed MLA step, `q_latent[h] = q[h] @ w_uk[h]` and
# `out[h] = o_latent[h] @ w_uv[h]^T`. Inputs are fp16 normal draws (q, o
# standard; weights scale 0.05), the golden float64 on the same fp16 values, so
# the error is the kernel's fp32 accumulation and its single fp16 rounding:
# pass when every element is within 2^-9 relative plus 1e-3 of the peak.
#
# `glm53_absorb_rows`, the products of the stock graph op over any number of
# tokens, runs at 64 heads, where the row strides exceed the 16-bit field
# of a 2-D DMA.
# Its pad columns hold NaN on the way in and must not change on the way out.
#
# Each of the two bodies' cases then times the stage:
# a launch that repeats the body `_REPS` times,
# so the launch's own control cost is divided away.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_absorb.mojo.test

from std.python import Python, PythonObject
from std.sys import exit
from std.time import perf_counter_ns

from max.gpu.host import DeviceBuffer, DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.glm53.absorb import (
    F16Ptr,
    absorb_o_body,
    absorb_q_body,
    check_absorb_dims,
    glm53_absorb_rows,
)
from builtin_kernels.qaic.glm53.mla import GLM53_MLA_LATENT_DIM
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _QK = 256
comptime _V = 256
comptime _LATENT = GLM53_MLA_LATENT_DIM
comptime _REPS = 200
comptime _RTOL = 2.0**-9
comptime _ATOL_PEAK = 1e-3


def _q_kernel[
    num_cores: Int
](
    q: F16Ptr,
    kv_b: F16Ptr,
    result: F16Ptr,
    heads: Int,
    qk: Int,
    v: Int,
    latent: Int,
    reps: Int,
):
    for _ in range(reps):
        absorb_q_body[num_cores](q, kv_b, result, heads, qk, v, latent)


def _o_kernel[
    num_cores: Int
](
    o: F16Ptr,
    kv_b: F16Ptr,
    result: F16Ptr,
    heads: Int,
    qk: Int,
    v: Int,
    latent: Int,
    reps: Int,
):
    for _ in range(reps):
        absorb_o_body[num_cores](o, kv_b, result, heads, qk, v, latent)


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](Int(py=array.size))
    ctx.enqueue_copy(buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]())
    return buffer^


def _to_host[
    dtype: DType
](ctx: DeviceContext, buffer: DeviceBuffer[dtype], array: PythonObject) raises:
    ctx.enqueue_copy(array.ctypes.data.unsafe_get_as_pointer[dtype](), buffer)
    ctx.synchronize()


def _launch_q(
    ctx: DeviceContext,
    q: F16Ptr,
    kv_b: F16Ptr,
    result: F16Ptr,
    heads: Int,
    reps: Int,
) raises:
    comptime kernel = _q_kernel[DRAGONFLY_NUM_CORES]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
        compiled,
        q,
        kv_b,
        result,
        heads,
        _QK,
        _V,
        _LATENT,
        reps,
    )


def _launch_o(
    ctx: DeviceContext,
    o: F16Ptr,
    kv_b: F16Ptr,
    result: F16Ptr,
    heads: Int,
    reps: Int,
) raises:
    comptime kernel = _o_kernel[DRAGONFLY_NUM_CORES]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
        compiled,
        o,
        kv_b,
        result,
        heads,
        _QK,
        _V,
        _LATENT,
        reps,
    )


def _run_case(
    ctx: DeviceContext,
    np: PythonObject,
    golden: PythonObject,
    heads: Int,
    seed: Int,
) raises -> Bool:
    check_absorb_dims(heads, _QK, _V, _LATENT)
    var rng = np.random.default_rng(seed)
    var q = rng.standard_normal(Python.tuple(heads, _QK)).astype(np.float16)
    var o = rng.standard_normal(Python.tuple(heads, _LATENT)).astype(np.float16)
    var kv_b = (
        rng.standard_normal(Python.tuple(heads, _QK + _V, _LATENT)) * 0.05
    ).astype(np.float16)
    var w64 = kv_b.astype(np.float64)
    var w_uk = np.take(w64, np.arange(_QK), axis=1)
    var w_uv = np.take(w64, np.arange(_QK, _QK + _V), axis=1)
    var expected_q = np.einsum("hd,hdj->hj", q.astype(np.float64), w_uk)
    var expected_o = np.einsum("hj,hrj->hr", o.astype(np.float64), w_uv)

    var q_d = _to_device[.float16](ctx, q)
    var o_d = _to_device[.float16](ctx, o)
    var kv_d = _to_device[.float16](ctx, kv_b)
    var out_q_d = ctx.enqueue_create_buffer[.float16](heads * _LATENT)
    var out_o_d = ctx.enqueue_create_buffer[.float16](heads * _V)
    ctx.synchronize()

    var q_p = q_d.unsafe_ptr().as_unsafe_any_origin()
    var o_p = o_d.unsafe_ptr().as_unsafe_any_origin()
    var kv_p = kv_d.unsafe_ptr().as_unsafe_any_origin()
    var out_q_p = out_q_d.unsafe_ptr().as_unsafe_any_origin()
    var out_o_p = out_o_d.unsafe_ptr().as_unsafe_any_origin()

    _launch_q(ctx, q_p, kv_p, out_q_p, heads, 1)
    _launch_o(ctx, o_p, kv_p, out_o_p, heads, 1)
    ctx.synchronize()
    var got_q = golden.empty(Python.list(heads, _LATENT), "float16")
    var got_o = golden.empty(Python.list(heads, _V), "float16")
    _to_host(ctx, out_q_d, got_q)
    _to_host(ctx, out_o_d, got_o)

    var ok = True
    var peak_q = Float64(py=np.abs(expected_q).max())
    var rq = golden.report(
        String("absorb_q heads ", heads),
        got_q,
        expected_q,
        _ATOL_PEAK * peak_q,
        _RTOL,
    )
    print(rq[1])
    if not rq[0].__bool__():
        ok = False
    var peak_o = Float64(py=np.abs(expected_o).max())
    var ro = golden.report(
        String("absorb_o heads ", heads),
        got_o,
        expected_o,
        _ATOL_PEAK * peak_o,
        _RTOL,
    )
    print(ro[1])
    if not ro[0].__bool__():
        ok = False

    # Steady-state time per stage: `_REPS` bodies in one launch, a warm-up
    # launch first, then the mean over the timed one.
    for which in range(2):
        for run in range(2):
            var t0 = perf_counter_ns()
            if which == 0:
                _launch_q(ctx, q_p, kv_p, out_q_p, heads, _REPS)
            else:
                _launch_o(ctx, o_p, kv_p, out_o_p, heads, _REPS)
            ctx.synchronize()
            var t1 = perf_counter_ns()
            if run == 1:
                var weight_mib = Float64(heads * _QK * _LATENT * 2) / 1048576.0
                var us = Float64(t1 - t0) / 1000.0 / Float64(_REPS)
                print(
                    String(
                        "absorb_",
                        "q" if which == 0 else "o",
                        " heads ",
                        heads,
                        ": ",
                        us,
                        " us per stage (",
                        weight_mib,
                        " MiB of weights, ",
                        weight_mib * 1.048576 / us * 1000.0,
                        " GB/s)",
                    )
                )
    return ok


def _run_rows_case[
    pad: Int
](
    ctx: DeviceContext,
    np: PythonObject,
    golden: PythonObject,
    tokens: Int,
    heads: Int,
    inner: Int,
    outer: Int,
) raises -> Bool:
    var rng = np.random.default_rng(tokens)
    var x = rng.standard_normal(Python.tuple(tokens, heads, inner)).astype(
        np.float16
    )
    var w = (
        rng.standard_normal(Python.tuple(heads, outer, inner)) * 0.05
    ).astype(np.float16)
    var expected = np.einsum(
        "thi,hoi->tho",
        x.astype(np.float64),
        w.astype(np.float64),
        optimize=True,
    )
    var peak = Float64(py=np.abs(expected).max())
    var pad_shape = Python.tuple(tokens, heads, pad)
    var padded_x = np.concatenate(
        Python.list(x, np.full(pad_shape, np.nan, np.float16)), axis=2
    )
    expected = np.concatenate(Python.list(expected, np.ones(pad_shape)), axis=2)
    var got = np.ones(
        Python.tuple(tokens, heads, outer + pad), dtype=np.float16
    )

    var x_d = _to_device[.float16](ctx, padded_x)
    var w_d = _to_device[.float16](ctx, w)
    var got_d = _to_device[.float16](ctx, got)
    glm53_absorb_rows[x_pad=pad, out_pad=pad](
        ctx,
        x_d.unsafe_ptr(),
        w_d.unsafe_ptr(),
        got_d.unsafe_ptr(),
        tokens,
        heads,
        inner,
        outer,
    )
    ctx.synchronize()
    _to_host(ctx, got_d, got)
    var r = golden.report(
        String("absorb_rows ", tokens, " tokens heads ", heads, " pad ", pad),
        got,
        expected,
        _ATOL_PEAK * peak,
        _RTOL,
    )
    print(r[1])
    return r[0].__bool__()


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_golden")
    var np = Python.import_module("numpy")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var heads: List[Int] = [8, 16]
        for i in range(len(heads)):
            if not _run_case(ctx, np, golden, heads[i], 601 + i):
                all_ok = False
        # One row, a tail after a whole chunk of 32, and three chunks.
        var tokens: List[Int] = [1, 33, 70]
        for i in range(len(tokens)):
            if not _run_rows_case[64](
                ctx, np, golden, tokens[i], 64, _QK, _LATENT
            ):
                all_ok = False
            if not _run_rows_case[0](
                ctx, np, golden, tokens[i], 64, _LATENT, _V
            ):
                all_ok = False
    print("glm53 absorb:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
