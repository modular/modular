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
# The stock `hyper_connection.gates` kernel (`mhc_gates`) on one SoC,
# against the float64 numpy golden `mhc_gates` (`glm53_golden.py`),
# at the `hc_mult` of 4 of GLM-5.3-Flash.
# The inputs are `mix [T, 24]`, `base [24]`, and `scale [3]` in fp32,
# with `hc_eps` a runtime scalar.
#
# Cases (seeds in `glm53_golden.MHC_GATES_CASES`):
# T = 1 (decode), 17, 64, 1031 (a prefill chunk, spread over every NSP),
# and 4100 (a second tile on the first NSPs),
# with 20 Sinkhorn iterations and the checkpoint `base` and `scale` of layer 0,
# then T = 64 with random gates, with `hc_eps` 1e-3,
# and with one Sinkhorn iteration.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_mhc_gates.mojo.test

from std.math import nan
from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.mhc import mhc_gates

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
# The `exp_approx_fp32` relative error of 1.05e-4 moves a sigmoid
# by at most 2.6e-5 (5.3e-5 for `post`, which doubles it),
# and a softmax entry of `comb` by at most 5.3e-5 before the Sinkhorn passes,
# about 4x under these.
comptime _REL_RMS = 1e-4
comptime _MAX_ABS = 2e-4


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


def _run_case[
    sinkhorn_iters: Int
](ctx: DeviceContext, golden: PythonObject, name: String) raises -> Bool:
    var inputs = golden.mhc_gates_named(name)
    if Int(py=inputs["sinkhorn_iters"]) != sinkhorn_iters:
        raise Error("mhc_gates ", name, ": golden iterations differ")
    var tokens = Int(py=inputs["mix"].shape[0])
    var hc_eps = Float32(py=inputs["hc_eps"])

    var mix_d = _to_device[.float32](ctx, inputs["mix"])
    var base_d = _to_device[.float32](ctx, inputs["base"])
    var scale_d = _to_device[.float32](ctx, inputs["scale"])
    var pre_d = ctx.enqueue_create_buffer[.float32](tokens * 4)
    var post_d = ctx.enqueue_create_buffer[.float32](tokens * 4)
    var comb_d = ctx.enqueue_create_buffer[.float32](tokens * 16)
    # NaN fails the finite check, so a skipped store cannot pass.
    ctx.enqueue_memset(pre_d, nan[DType.float32]())
    ctx.enqueue_memset(post_d, nan[DType.float32]())
    ctx.enqueue_memset(comb_d, nan[DType.float32]())
    ctx.synchronize()

    mhc_gates[sinkhorn_iters=sinkhorn_iters](
        mix_d.unsafe_ptr().as_unsafe_any_origin(),
        base_d.unsafe_ptr().as_unsafe_any_origin(),
        scale_d.unsafe_ptr().as_unsafe_any_origin(),
        pre_d.unsafe_ptr().as_unsafe_any_origin(),
        post_d.unsafe_ptr().as_unsafe_any_origin(),
        comb_d.unsafe_ptr().as_unsafe_any_origin(),
        tokens,
        hc_eps,
        ctx,
    )
    ctx.synchronize()

    var pre = golden.empty(inputs["pre_ref"].shape, "float32")
    var post = golden.empty(inputs["post_ref"].shape, "float32")
    var comb = golden.empty(inputs["comb_ref"].shape, "float32")
    _to_host(ctx, pre_d, pre)
    _to_host(ctx, post_d, post)
    _to_host(ctx, comb_d, comb)

    var reports = [
        golden.rms_report(
            String("mhc_gates ", name, " pre"),
            pre,
            inputs["pre_ref"],
            _REL_RMS,
            _MAX_ABS,
        ),
        golden.rms_report(
            String("mhc_gates ", name, " post"),
            post,
            inputs["post_ref"],
            _REL_RMS,
            _MAX_ABS,
        ),
        golden.rms_report(
            String("mhc_gates ", name, " comb"),
            comb,
            inputs["comb_ref"],
            _REL_RMS,
            _MAX_ABS,
        ),
    ]
    var ok = True
    for report in reports:
        print(report[1])
        ok = ok and report[0].__bool__()
    return ok


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_golden")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var names: List[String] = [
            "T1",
            "T17",
            "T64",
            "T1031",
            "T4100",
            "T64_random_gates",
            "T64_eps",
        ]
        for name in names:
            if not _run_case[20](ctx, golden, name):
                all_ok = False
        for name in ["T64_iters1", "T64_eps_iters1"]:
            if not _run_case[1](ctx, golden, name):
                all_ok = False
    print("mhc_gates:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
