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
# `test_mhc_mapping_shifted.mojo` with fp32 streams: the single-rounding
# `mhc_write_back` of fp32 streams and an fp16 `y`, then
# `mhc_mapping_shifted` with an fp16 `fn` and an fp32 `collapsed`, against
# the same float64 golden (`mhc_shifted_golden.py`) at DeepSeek-V4.1-Flash's
# replicated shape.
#
# Cases: T = 1, 2, 7, 17, 64, 131 and 1031 tokens at the fp16 test's
# magnitudes, then T = 7 and 64 at magnitudes around exp(10), where the new
# streams pass fp16's 65504. The new streams must be within one fp32 step of
# the exact write-back plus an fp32 sum's rounding error, and `collapsed`
# within the same of the exact collapse of the kernel's own new streams;
# `pre`, `post` and `comb`, and `collapsed` at the fp16 magnitudes, take the
# fp16 test's fp32 tolerances. Only AI200 runs the model with fp32
# streams, so the test skips on AI100.
#
# Run:
#   ./bazelw test --config=local-ai200 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_mhc_mapping_shifted_f32.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer
from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max.target import is_aic200

from builtin_kernels.qaic.glm53.mhc import (
    mhc_mapping_shifted,
    mhc_write_back_f32,
)

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
# The fp32 tolerances of `test_glm53_mhc_mapping.mojo`.
comptime _F32_REL_RMS = 1e-3
comptime _F32_MAX_ABS = 1e-2
comptime _F16_MAX = 65504.0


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
    large: Bool,
) raises -> Bool:
    var np = Python.import_module("numpy")
    var log_magnitude = Python.tuple(9.5, 10.5) if large else Python.tuple(
        -2.0, 3.0
    )
    var inputs = mhc.make_case(tokens, seed, np.float32, log_magnitude)
    var hidden = Int(py=mhc.HIDDEN)

    var streams_d = _to_device[.float32](ctx, inputs["streams"])
    var out_d = _to_device[.float16](ctx, inputs["out"])
    var post_in_d = _to_device[.float32](ctx, inputs["post"])
    var comb_in_d = _to_device[.float32](ctx, inputs["comb"])
    var prev_pre_d = _to_device[.float32](ctx, inputs["prev_pre"])
    var fn_d = _to_device[.float16](ctx, inputs["fn"])
    var base_d = _to_device[.float32](ctx, inputs["base"])
    var scale_d = _to_device[.float32](ctx, inputs["scale"])
    var new_streams_d = ctx.enqueue_create_buffer[.float32](tokens * 4 * hidden)
    var pre_d = ctx.enqueue_create_buffer[.float32](tokens * 4)
    var post_d = ctx.enqueue_create_buffer[.float32](tokens * 4)
    var comb_d = ctx.enqueue_create_buffer[.float32](tokens * 16)
    var collapsed_d = ctx.enqueue_create_buffer[.float32](tokens * hidden)
    ctx.synchronize()

    mhc_write_back_f32(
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

    var new_streams = np.empty(inputs["new_streams_ref"].shape, "float32")
    var pre = np.empty(inputs["pre_ref"].shape, "float32")
    var post = np.empty(inputs["post_ref"].shape, "float32")
    var comb = np.empty(inputs["comb_ref"].shape, "float32")
    var collapsed = np.empty(inputs["collapsed_ref"].shape, "float32")
    _to_host(ctx, new_streams_d, new_streams)
    _to_host(ctx, pre_d, pre)
    _to_host(ctx, post_d, post)
    _to_host(ctx, comb_d, comb)
    _to_host(ctx, collapsed_d, collapsed)

    var label = String("mhc shifted fp32 T", tokens, " large" if large else "")
    var own = mhc.collapse_exact(inputs["prev_pre"], new_streams)
    var reports: List[PythonObject] = [
        mhc.single_rounding_report(
            label + " write_back",
            new_streams,
            inputs["new_streams_exact"],
            inputs["new_streams_terms"],
            np.float32,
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
        mhc.single_rounding_report(
            label + " collapsed", collapsed, own[0], own[1], np.float32
        ),
    ]
    if not large:
        reports.append(
            golden.rms_report(
                label + " collapsed vs golden",
                collapsed,
                inputs["collapsed_ref"],
                _F32_REL_RMS,
                _F32_MAX_ABS,
            )
        )
    var ok = True
    for report in reports:
        print(report[1])
        ok = ok and report[0].__bool__()
    if large:
        var peak = Float64(py=np.abs(inputs["new_streams_exact"]).max())
        var past_f16 = peak > _F16_MAX
        print(
            label,
            "max |new streams|:",
            peak,
            "past fp16" if past_f16 else "NOT past fp16 -> FAIL",
        )
        ok = ok and past_f16
    return ok


def main() raises:
    comptime if not is_aic200():
        print("mhc mapping shifted fp32: fp32 streams are AI200 only, skipped")
        return
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_golden")
    var mhc = Python.import_module("mhc_shifted_golden")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var tokens: List[Int] = [1, 2, 7, 17, 64, 131, 1031]
        for i in range(len(tokens)):
            if not _run_case(ctx, golden, mhc, tokens[i], 5201 + i, False):
                all_ok = False
        var large_tokens: List[Int] = [7, 64]
        for i in range(len(large_tokens)):
            if not _run_case(ctx, golden, mhc, large_tokens[i], 5301 + i, True):
                all_ok = False
    print("mhc mapping shifted fp32:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
