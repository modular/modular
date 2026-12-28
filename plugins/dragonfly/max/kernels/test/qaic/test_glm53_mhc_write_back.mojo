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
# `hyper_connection.glm53.mhc.write_back` on one SoC against the numpy golden of the torch
# oracle's `mhc_write_back` (`glm53_golden.py`), at GLM-5.3-Flash's replicated
# shape: streams `[T, 4, 4096]` and `y [T, 4096]` fp16, `post [T, 4]` and
# `comb [T, 4, 4]` fp32 from the mapping golden.
#
# The oracle works in the model dtype, so the golden reproduces its three fp16
# roundings (`post * y`, `comb^T @ streams`, their sum) and the kernel must
# match it to one fp16 ulp of the result plus one of the rounded mixed term:
# the only freedom left is the order of the 4-term sum inside the matmul
# rounding, and a rounding it flips survives the final add.
#
# Cases (seeds in `glm53_golden.MHC_CASES`): T = 1, 17, 64, 128, 1024, 1031,
# 2048, and a second
# T = 64 draw.
#
# With `single_rounding`, the stock `hyper_connection.mhc.post` evaluation,
# the result is graded against `glm53_golden.mhc_post_named`:
# `post * y + comb^T @ streams` in float64 rounded once to fp16.
# The fp32 sum moves a result by at most one fp16 ulp (a rounding it flips),
# plus the fp32 rounding of its terms where they cancel.
# Cases: T = 1, 64, 1031.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_mhc_write_back.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.mhc import mhc_write_back

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _RTOL = 2.0**-9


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
    single_rounding: Bool = False
](ctx: DeviceContext, golden: PythonObject, name: String) raises -> Bool:
    var inputs: PythonObject
    comptime if single_rounding:
        inputs = golden.mhc_post_named(name)
    else:
        inputs = golden.mhc_write_back_named(name)
    var streams = inputs["streams"]
    var tokens = Int(py=streams.shape[0])
    var hidden = Int(py=streams.shape[2])

    var streams_d = _to_device[.float16](ctx, streams)
    var y_d = _to_device[.float16](ctx, inputs["y"])
    var post_d = _to_device[.float32](ctx, inputs["post"])
    var comb_d = _to_device[.float32](ctx, inputs["comb"])
    var out_d = ctx.enqueue_create_buffer[.float16](Int(py=streams.size))
    ctx.synchronize()

    mhc_write_back[single_rounding=single_rounding](
        streams_d.unsafe_ptr().as_unsafe_any_origin(),
        y_d.unsafe_ptr().as_unsafe_any_origin(),
        post_d.unsafe_ptr().as_unsafe_any_origin(),
        comb_d.unsafe_ptr().as_unsafe_any_origin(),
        out_d.unsafe_ptr().as_unsafe_any_origin(),
        tokens,
        hidden,
        ctx,
    )
    ctx.synchronize()

    var out = golden.empty(streams.shape, "float16")
    _to_host(ctx, out_d, out)
    var report = golden.report(
        String(
            "mhc_write_back ",
            "single_rounding " if single_rounding else "",
            name,
            " streams_out",
        ),
        out,
        inputs["out_ref"],
        1.0,
        0.0 if single_rounding else _RTOL,
        inputs["out_atol"],
    )
    print(report[1])
    return report[0].__bool__()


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
        var post_names: List[String] = ["T1", "T64", "T1031"]
        for name in post_names:
            if not _run_case[True](ctx, golden, name):
                all_ok = False
    print("mhc_write_back:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
