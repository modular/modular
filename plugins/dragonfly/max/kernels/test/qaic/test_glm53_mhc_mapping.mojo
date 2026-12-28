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
# `hyper_connection.glm53.mhc.mapping` on one SoC against the numpy golden of the torch
# oracle's `mhc_mapping` (`glm53_golden.py`), at GLM-5.3-Flash's replicated
# shape: 4 streams of 4096 fp16, `fn [24, 16384]` fp16, `base` and `scale`
# fp32, 20 Sinkhorn iterations, `hc_eps` 1e-6, `rms_norm_eps` 1e-5.
#
# Cases (seeds in `glm53_golden.MHC_CASES`): T = 1, 17, 64, 128, 1024, 1031 and
# 2048 tokens with layer 0's checkpoint `base` and `scale`, and T = 64 with
# random gates. The golden is float64, so `post` and `comb` measure the
# kernel's fp32 arithmetic and approximate exp, and `collapsed` adds its single
# fp16 rounding.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_mhc_mapping.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.mhc import mhc_mapping

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
# exp_approx_fp32's 1.05e-4 via sigmoid/softmax; collapsed adds fp16 2^-11.
comptime _F32_REL_RMS = 1e-3
comptime _F16_REL_RMS = 1e-3 + 2.0**-11
comptime _F32_MAX_ABS = 1e-2
comptime _F16_MAX_ABS = 0.25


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


def _run_case(
    ctx: DeviceContext, golden: PythonObject, name: String
) raises -> Bool:
    var inputs = golden.mhc_mapping_named(name)
    var streams = inputs["streams"]
    var tokens = Int(py=streams.shape[0])
    var hidden = Int(py=streams.shape[2])

    var streams_d = _to_device[.float16](ctx, streams)
    var fn_d = _to_device[.float16](ctx, inputs["fn"])
    var base_d = _to_device[.float32](ctx, inputs["base"])
    var scale_d = _to_device[.float32](ctx, inputs["scale"])
    var post_d = ctx.enqueue_create_buffer[.float32](tokens * 4)
    var comb_d = ctx.enqueue_create_buffer[.float32](tokens * 16)
    var collapsed_d = ctx.enqueue_create_buffer[.float16](tokens * hidden)
    ctx.synchronize()

    mhc_mapping[sinkhorn_iters=20, hc_eps=1e-6, rms_norm_eps=1e-5](
        streams_d.unsafe_ptr().as_unsafe_any_origin(),
        fn_d.unsafe_ptr().as_unsafe_any_origin(),
        base_d.unsafe_ptr().as_unsafe_any_origin(),
        scale_d.unsafe_ptr().as_unsafe_any_origin(),
        post_d.unsafe_ptr().as_unsafe_any_origin(),
        comb_d.unsafe_ptr().as_unsafe_any_origin(),
        collapsed_d.unsafe_ptr().as_unsafe_any_origin(),
        tokens,
        hidden,
        ctx,
    )
    ctx.synchronize()

    var post = golden.empty(inputs["post_ref"].shape, "float32")
    var comb = golden.empty(inputs["comb_ref"].shape, "float32")
    var collapsed = golden.empty(inputs["collapsed_ref"].shape, "float16")
    _to_host(ctx, post_d, post)
    _to_host(ctx, comb_d, comb)
    _to_host(ctx, collapsed_d, collapsed)

    var reports = [
        golden.rms_report(
            String("mhc_mapping ", name, " post"),
            post,
            inputs["post_ref"],
            _F32_REL_RMS,
            _F32_MAX_ABS,
        ),
        golden.rms_report(
            String("mhc_mapping ", name, " comb"),
            comb,
            inputs["comb_ref"],
            _F32_REL_RMS,
            _F32_MAX_ABS,
        ),
        golden.rms_report(
            String("mhc_mapping ", name, " collapsed"),
            collapsed,
            inputs["collapsed_ref"],
            _F16_REL_RMS,
            _F16_MAX_ABS,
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
            "T128",
            "T1024",
            "T1031",
            "T2048",
            "T64_random_gates",
        ]
        for name in names:
            if not _run_case(ctx, golden, name):
                all_ok = False
    print("mhc_mapping:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
