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
# `moe.glm53.router.matmul_f32` on one SoC against a float64 numpy golden, at
# GLM-5.3-Flash's router shape: `logits = x @ W^T`, x [T, 4096] fp32, W
# [288, 4096] fp32 (the gate's stored `[num_experts, hidden]` layout), T = 1,
# 64 and 2048, fp32 throughout.
#
# Inputs are full-precision fp32 draws (x standard normal, W normal with the
# layer-3 checkpoint's scale, mean |w| about 0.025), seeds 501 to 503. The
# golden is float64 on the same fp32 values, so the error measures the
# kernel's fp32 arithmetic. Pass: every logit finite and max abs error at most
# 1e-4 * max|ref| (the H2 op probe's fp32 GEMV bound).
#
# At T = 2048 the test also selects 8 of 288 experts per token from the
# device logits and from the golden, two ways, and requires the same index set
# per row: by the raw logits, and as GLM routes (`noaux_tc`: sigmoid score
# plus a correction bias drawn over the checkpoint's [4.995, 14.515], seed
# 504).
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_router_matmul.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.router_matmul import router_matmul_f32

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _HIDDEN = 4096
comptime _EXPERTS = 288
comptime _TOP_K = 8
comptime _WEIGHT_STD = 0.031
comptime _REL_TOL = 1e-4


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


def _top_k_sets(np: PythonObject, values: PythonObject) raises -> PythonObject:
    """Each row's `_TOP_K` largest indices, ascending."""
    var order = np.argsort(np.negative(values), axis=1)
    return np.sort(np.take(order, np.arange(_TOP_K), axis=1), axis=1)


def _topk_mismatch_rows(
    np: PythonObject, got: PythonObject, expected: PythonObject
) raises -> Int:
    """Rows whose top `_TOP_K` index sets differ between the two."""
    var differ = np.not_equal(_top_k_sets(np, got), _top_k_sets(np, expected))
    return Int(py=np.any(differ, axis=1).sum())


def _min_selection_margin(
    np: PythonObject, values: PythonObject
) raises -> Float64:
    """The smallest gap, over rows, between the `_TOP_K`-th and the next
    largest value: a selection flips only where an error exceeds it."""
    var ascending = np.sort(values, axis=1)
    var columns = Int(py=values.shape[1])
    var kth = np.take(ascending, columns - _TOP_K, axis=1)
    var following = np.take(ascending, columns - _TOP_K - 1, axis=1)
    return Float64(py=np.subtract(kth, following).min())


def _sigmoid(np: PythonObject, values: PythonObject) raises -> PythonObject:
    var negated = np.negative(values.astype(np.float64))
    return np.divide(1.0, np.add(1.0, np.exp(negated)))


def _run_case(
    ctx: DeviceContext,
    np: PythonObject,
    golden: PythonObject,
    tokens: Int,
    seed: Int,
) raises -> Bool:
    var rng = np.random.default_rng(seed)
    var x = rng.standard_normal(Python.tuple(tokens, _HIDDEN), dtype=np.float32)
    var w = (
        rng.standard_normal(Python.tuple(_EXPERTS, _HIDDEN)) * _WEIGHT_STD
    ).astype(np.float32)
    var expected = np.matmul(x.astype(np.float64), w.astype(np.float64).T)

    var x_d = _to_device[.float32](ctx, x)
    var w_d = _to_device[.float32](ctx, w)
    var out_d = ctx.enqueue_create_buffer[.float32](tokens * _EXPERTS)
    ctx.synchronize()

    router_matmul_f32(
        x_d.unsafe_ptr().as_unsafe_any_origin(),
        w_d.unsafe_ptr().as_unsafe_any_origin(),
        out_d.unsafe_ptr().as_unsafe_any_origin(),
        tokens,
        _HIDDEN,
        _EXPERTS,
        ctx,
    )
    ctx.synchronize()

    var out = golden.empty(Python.list(tokens, _EXPERTS), "float32")
    _to_host(ctx, out_d, out)

    var peak = Float64(py=np.abs(expected).max())
    var report = golden.report(
        String("router_matmul_f32 T", tokens, " logits"),
        out,
        expected,
        _REL_TOL * peak,
        0.0,
    )
    print(report[1])
    var ok = report[0].__bool__()

    if tokens >= 2048:
        var by_logit = _topk_mismatch_rows(np, out, expected)
        var bias = np.random.default_rng(504).uniform(4.995, 14.515, _EXPERTS)
        var got_score = np.add(_sigmoid(np, out), bias)
        var expected_score = np.add(_sigmoid(np, expected), bias)
        var by_route = _topk_mismatch_rows(np, got_score, expected_score)
        print(
            String(
                "router_matmul_f32 T",
                tokens,
                " top",
                _TOP_K,
                " index sets differing: by logit ",
                by_logit,
                "/",
                tokens,
                ", by noaux_tc score ",
                by_route,
                "/",
                tokens,
                "; smallest golden selection margin: logit ",
                _min_selection_margin(np, expected),
                ", score ",
                _min_selection_margin(np, expected_score),
            )
        )
        if by_logit != 0 or by_route != 0:
            ok = False
    return ok


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_golden")
    var np = Python.import_module("numpy")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var tokens: List[Int] = [1, 64, 2048]
        for i in range(len(tokens)):
            if not _run_case(ctx, np, golden, tokens[i], 501 + i):
                all_ok = False
    print("router_matmul_f32:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
