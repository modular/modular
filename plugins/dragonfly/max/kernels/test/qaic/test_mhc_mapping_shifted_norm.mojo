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
# `mhc_mapping_shifted_norm` on one SoC against the two launches it replaces,
# `mhc_mapping_shifted` and then `rms_norm` of `collapsed` (the
# `mo.composite.reduce.rms_norm` body, no weight offset, rounded before the
# weight): `pre`, `post`, `comb` and `normed` must be equal bit for bit.
#
# Cases: DeepSeek-V4.1-Flash's replicated shape (`mhc_shifted_golden.py`: 4
# streams of 5120 fp16, 20 Sinkhorn iterations, `hc_eps` 1e-6,
# `rms_norm_eps` 1e-20) at T = 1 on every core, on one core and on two cores,
# each launched 12 times over poisoned outputs and scratch; T = 2 and 7
# (the two-launch path); and a hidden of 1088 at T = 1. `pre`, `post` and
# `comb` are also checked against the float64 golden.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_mhc_mapping_shifted_norm.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.mhc import (
    mhc_mapping_shifted,
    mhc_mapping_shifted_norm,
)
from builtin_kernels.qaic.rms_norm import rms_norm
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _ITERS = 20
comptime _HC_EPS = Float32(1e-6)
comptime _RMS_EPS = Float32(1e-20)
comptime _NORM_EPS = Float32(1e-6)
# The tolerances of `test_mhc_mapping_shifted.mojo`.
comptime _F32_REL_RMS = 1e-3
comptime _F32_MAX_ABS = 1e-2
comptime _REPEATS = 12


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](Int(py=array.size))
    ctx.enqueue_copy(buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]())
    return buffer^


def _host[
    dtype: DType
](
    ctx: DeviceContext, np: PythonObject, buffer: DeviceBuffer[dtype]
) raises -> PythonObject:
    var out = np.empty(Python.list(len(buffer)), String(dtype))
    ctx.enqueue_copy(out.ctypes.data.unsafe_get_as_pointer[dtype](), buffer)
    ctx.synchronize()
    return out


def _p[
    dtype: DType
](mut buffer: DeviceBuffer[dtype]) -> Pointer[
    Scalar[dtype], MutUnsafeAnyOrigin
]:
    return buffer.unsafe_ptr().as_unsafe_any_origin()


def _inputs(
    np: PythonObject, mhc: PythonObject, tokens: Int, hidden: Int, seed: Int
) raises -> PythonObject:
    """`(streams, fn, base, scale, prev_pre, gamma)` as numpy arrays."""
    var rng = np.random.default_rng(seed)
    var gamma = (rng.standard_normal(Python.list(hidden)) * 0.25 + 1.0).astype(
        "float16"
    )
    if hidden == Int(py=mhc.HIDDEN):
        var golden_case = mhc.make_case(tokens, seed)
        return Python.list(
            golden_case["new_streams_ref"],
            golden_case["fn"],
            golden_case["base"],
            golden_case["scale"],
            golden_case["prev_pre"],
            gamma,
        )
    var streams = (
        rng.standard_normal(Python.list(tokens, 4, hidden)) * 4.0
    ).astype("float16")
    var hc_fn = (
        rng.standard_normal(Python.list(24, 4 * hidden)) * 0.033
    ).astype("float16")
    var prev_pre = rng.uniform(0.0, 1.0, Python.list(tokens, 4)).astype(
        "float32"
    )
    return Python.list(
        streams, hc_fn, mhc.BASE.copy(), mhc.SCALE.copy(), prev_pre, gamma
    )


def _run_case[
    num_cores: Int
](
    ctx: DeviceContext,
    np: PythonObject,
    golden: PythonObject,
    mhc: PythonObject,
    tokens: Int,
    hidden: Int,
    repeats: Int,
    seed: Int,
) raises -> Bool:
    var inputs = _inputs(np, mhc, tokens, hidden, seed)
    var streams = _to_device[.float16](ctx, inputs[0])
    var hc_fn = _to_device[.float16](ctx, inputs[1])
    var base = _to_device[.float32](ctx, inputs[2])
    var scale = _to_device[.float32](ctx, inputs[3])
    var prev_pre = _to_device[.float32](ctx, inputs[4])
    var gamma = _to_device[.float16](ctx, inputs[5])

    var ref_pre = ctx.enqueue_create_buffer[.float32](tokens * 4)
    var ref_post = ctx.enqueue_create_buffer[.float32](tokens * 4)
    var ref_comb = ctx.enqueue_create_buffer[.float32](tokens * 16)
    var ref_collapsed = ctx.enqueue_create_buffer[.float16](tokens * hidden)
    var ref_normed = ctx.enqueue_create_buffer[.float16](tokens * hidden)
    var pre = ctx.enqueue_create_buffer[.float32](tokens * 4)
    var post = ctx.enqueue_create_buffer[.float32](tokens * 4)
    var comb = ctx.enqueue_create_buffer[.float32](tokens * 16)
    var normed = ctx.enqueue_create_buffer[.float16](tokens * hidden)
    var scratch = ctx.enqueue_create_buffer[.float16](tokens * hidden)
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
        hidden,
        ctx,
    )
    rms_norm[num_cores=DRAGONFLY_NUM_CORES, multiply_before_cast=False](
        _p(ref_collapsed),
        _p(ref_normed),
        _p(gamma),
        tokens,
        hidden,
        _NORM_EPS,
        Float16(0),
        ctx,
    )
    var want = Python.list(
        _host(ctx, np, ref_pre),
        _host(ctx, np, ref_post),
        _host(ctx, np, ref_comb),
        _host(ctx, np, ref_normed),
    )

    var label = String(
        "mhc shifted norm T", tokens, " hidden ", hidden, " cores ", num_cores
    )
    var ok = True
    for launch in range(repeats):
        # Every launch starts from a poison value, so a stale read shows.
        ctx.enqueue_memset(pre, Float32.max)
        ctx.enqueue_memset(post, Float32.max)
        ctx.enqueue_memset(comb, Float32.max)
        ctx.enqueue_memset(normed, Float16.max)
        ctx.enqueue_memset(scratch, Float16.max)
        mhc_mapping_shifted_norm[
            sinkhorn_iters=_ITERS,
            hc_eps=_HC_EPS,
            rms_norm_eps=_RMS_EPS,
            norm_epsilon=_NORM_EPS,
            num_cores=num_cores,
        ](
            _p(streams),
            _p(hc_fn),
            _p(base),
            _p(scale),
            _p(prev_pre),
            _p(gamma),
            _p(pre),
            _p(post),
            _p(comb),
            _p(normed),
            _p(scratch),
            tokens,
            hidden,
            ctx,
        )
        ctx.synchronize()
        var got = Python.list(
            _host(ctx, np, pre),
            _host(ctx, np, post),
            _host(ctx, np, comb),
            _host(ctx, np, normed),
        )
        var names = ["pre", "post", "comb", "normed"]
        for i in range(4):
            if not np.array_equal(got[i], want[i]).__bool__():
                ok = False
                var diff = np.abs(
                    got[i].astype("float64") - want[i].astype("float64")
                )
                print(
                    label,
                    " launch ",
                    launch,
                    ": ",
                    names[i],
                    " differs, max abs ",
                    diff.max(),
                    " at ",
                    np.count_nonzero(diff),
                    " elements",
                    sep="",
                )
        if launch == 0 and hidden == Int(py=mhc.HIDDEN):
            var golden_case = mhc.make_case(tokens, seed)
            var refs = Python.list(
                golden_case["pre_ref"],
                golden_case["post_ref"],
                golden_case["comb_ref"],
            )
            for i in range(3):
                var report = golden.rms_report(
                    label + " " + names[i],
                    got[i].reshape(refs[i].shape),
                    refs[i],
                    _F32_REL_RMS,
                    _F32_MAX_ABS,
                )
                print(report[1])
                ok = ok and report[0].__bool__()
    print(label, ": ", "exact" if ok else "MISMATCH", sep="")
    return ok


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var np = Python.import_module("numpy")
    var golden = Python.import_module("glm53_golden")
    var mhc = Python.import_module("mhc_shifted_golden")
    var hidden = Int(py=mhc.HIDDEN)
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        all_ok = (
            _run_case[DRAGONFLY_NUM_CORES](
                ctx, np, golden, mhc, 1, hidden, _REPEATS, 5301
            )
            and all_ok
        )
        all_ok = (
            _run_case[1](ctx, np, golden, mhc, 1, hidden, 3, 5302) and all_ok
        )
        all_ok = (
            _run_case[2](ctx, np, golden, mhc, 1, hidden, 3, 5303) and all_ok
        )
        all_ok = (
            _run_case[DRAGONFLY_NUM_CORES](
                ctx, np, golden, mhc, 1, 1088, _REPEATS, 5304
            )
            and all_ok
        )
        all_ok = (
            _run_case[DRAGONFLY_NUM_CORES](
                ctx, np, golden, mhc, 2, hidden, 1, 5305
            )
            and all_ok
        )
        all_ok = (
            _run_case[DRAGONFLY_NUM_CORES](
                ctx, np, golden, mhc, 7, hidden, 1, 5306
            )
            and all_ok
        )
    print("mhc mapping shifted norm:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
