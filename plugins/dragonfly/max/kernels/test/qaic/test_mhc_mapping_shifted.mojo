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
# One shifted mHC step on one SoC, the single-rounding `mhc_write_back` and
# then `mhc_mapping_shifted`, against the float64 golden of the fused
# `mega_mhc` step with `shifted=True` (`mhc_shifted_golden.py`), at
# DeepSeek-V4.1-Flash's replicated shape: 4 streams of 5120 fp16, `fn [24,
# 20480]` fp16, layer 3's `base` and `scale`, 20 Sinkhorn iterations,
# `hc_eps` 1e-6, `rms_norm_eps` 1e-20.
#
# Cases, smallest first: T = 1, 2, 7, 17, 64, 131 and 1031 tokens. The new
# streams must be within one fp16 step of the exact write-back plus an fp32
# sum's rounding error (which cancellation makes many steps); `pre`,
# `post` and `comb` measure the kernel's fp32 arithmetic and approximate exp
# against float64; `collapsed` adds its single fp16 rounding and must use the
# carried `prev_pre`, not this site's `pre`.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_mhc_mapping_shifted.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.mhc import mhc_mapping_shifted, mhc_write_back

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
# The tolerances of `test_glm53_mhc_mapping.mojo`.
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
    ctx: DeviceContext,
    golden: PythonObject,
    mhc: PythonObject,
    tokens: Int,
    seed: Int,
) raises -> Bool:
    var inputs = mhc.make_case(tokens, seed)
    var hidden = Int(py=mhc.HIDDEN)

    var streams_d = _to_device[.float16](ctx, inputs["streams"])
    var out_d = _to_device[.float16](ctx, inputs["out"])
    var post_in_d = _to_device[.float32](ctx, inputs["post"])
    var comb_in_d = _to_device[.float32](ctx, inputs["comb"])
    var prev_pre_d = _to_device[.float32](ctx, inputs["prev_pre"])
    var fn_d = _to_device[.float16](ctx, inputs["fn"])
    var base_d = _to_device[.float32](ctx, inputs["base"])
    var scale_d = _to_device[.float32](ctx, inputs["scale"])
    var new_streams_d = ctx.enqueue_create_buffer[.float16](tokens * 4 * hidden)
    var pre_d = ctx.enqueue_create_buffer[.float32](tokens * 4)
    var post_d = ctx.enqueue_create_buffer[.float32](tokens * 4)
    var comb_d = ctx.enqueue_create_buffer[.float32](tokens * 16)
    var collapsed_d = ctx.enqueue_create_buffer[.float16](tokens * hidden)
    ctx.synchronize()

    mhc_write_back[single_rounding=True](
        streams_d.unsafe_ptr().as_unsafe_any_origin(),
        out_d.unsafe_ptr().as_unsafe_any_origin(),
        post_in_d.unsafe_ptr().as_unsafe_any_origin(),
        comb_in_d.unsafe_ptr().as_unsafe_any_origin(),
        new_streams_d.unsafe_ptr().as_unsafe_any_origin(),
        tokens,
        hidden,
        ctx,
    )
    mhc_mapping_shifted[sinkhorn_iters=20, hc_eps=1e-6, rms_norm_eps=1e-20](
        new_streams_d.unsafe_ptr().as_unsafe_any_origin(),
        fn_d.unsafe_ptr().as_unsafe_any_origin(),
        base_d.unsafe_ptr().as_unsafe_any_origin(),
        scale_d.unsafe_ptr().as_unsafe_any_origin(),
        post_d.unsafe_ptr().as_unsafe_any_origin(),
        comb_d.unsafe_ptr().as_unsafe_any_origin(),
        collapsed_d.unsafe_ptr().as_unsafe_any_origin(),
        prev_pre_d.unsafe_ptr().as_unsafe_any_origin(),
        pre_d.unsafe_ptr().as_unsafe_any_origin(),
        tokens,
        hidden,
        ctx,
    )
    ctx.synchronize()

    var np = Python.import_module("numpy")
    var new_streams = np.empty(inputs["new_streams_ref"].shape, "float16")
    var pre = np.empty(inputs["pre_ref"].shape, "float32")
    var post = np.empty(inputs["post_ref"].shape, "float32")
    var comb = np.empty(inputs["comb_ref"].shape, "float32")
    var collapsed = np.empty(inputs["collapsed_ref"].shape, "float16")
    _to_host(ctx, new_streams_d, new_streams)
    _to_host(ctx, pre_d, pre)
    _to_host(ctx, post_d, post)
    _to_host(ctx, comb_d, comb)
    _to_host(ctx, collapsed_d, collapsed)

    var label = String("mhc shifted T", tokens)
    var reports = [
        mhc.single_rounding_report(
            label + " write_back",
            new_streams,
            inputs["new_streams_exact"],
            inputs["new_streams_terms"],
        ),
        golden.rms_report(
            label + " pre", pre, inputs["pre_ref"], _F32_REL_RMS, _F32_MAX_ABS
        ),
        golden.rms_report(
            label + " post",
            post,
            inputs["post_ref"],
            _F32_REL_RMS,
            _F32_MAX_ABS,
        ),
        golden.rms_report(
            label + " comb",
            comb,
            inputs["comb_ref"],
            _F32_REL_RMS,
            _F32_MAX_ABS,
        ),
        golden.rms_report(
            label + " collapsed",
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
    var mhc = Python.import_module("mhc_shifted_golden")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var tokens: List[Int] = [1, 2, 7, 17, 64, 131, 1031]
        for i in range(len(tokens)):
            if not _run_case(ctx, golden, mhc, tokens[i], 5101 + i):
                all_ok = False
    print("mhc mapping shifted:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
