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
# `moe.glm53.decode` on one SoC against the numpy golden of
# `glm53_moe_golden.py`, at the GLM-5.3-Flash TP8 device shape: hidden 4096,
# 288 MXFP4 experts with 256-row slices, an MXFP8 shared expert slice of 256,
# top 8, `swiglu_limit` 10, `routed_scaling_factor` 2.5.
#
# Cases: decode batches 1, 8 and 20 with the checkpoint's correction-bias
# range (the rows share most of their experts), batches 8 and 20 with a
# near-zero bias (the rows' experts rarely coincide, up to 160 active
# experts), 32 rows (one row past a pass on aic100), and a 128-token prefill
# chunk, which takes several passes of the op's phases in one launch. Pass: every output finite and within
# 4e-3 * max|ref| + 4e-3 * |ref| (a few fp16 ulps of the output, from fp32
# accumulation order moving the fp16 rounding of an intermediate).
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_moe_decode.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.moe_decode import (
    glm53_moe_decode,
    glm53_moe_rows_per_pass,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _HIDDEN = 4096
comptime _EXPERTS = 288
comptime _TOP_K = 8
comptime _MOE_DIM = 256
comptime _SHARED_DIM = 256
comptime _TOL = 4e-3


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](Int(py=array.size))
    ctx.enqueue_copy(buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]())
    return buffer^


def _run_case(
    ctx: DeviceContext,
    golden: PythonObject,
    moe: PythonObject,
    tokens: Int,
    seed: Int,
    spread: Bool,
) raises -> Bool:
    var inputs = moe.make_case(tokens, seed, spread)
    var expected = moe.reference(inputs)

    var x = _to_device[.float16](ctx, inputs["x"])
    var gate_weight = _to_device[.float16](ctx, inputs["gate_weight"])
    var bias = _to_device[.float32](ctx, inputs["bias"])
    var shared_gate = _to_device[.uint8](ctx, inputs["shared_gate"])
    var shared_up = _to_device[.uint8](ctx, inputs["shared_up"])
    var shared_down = _to_device[.uint8](ctx, inputs["shared_down"])
    var experts_gate = _to_device[.uint8](ctx, inputs["experts_gate"])
    var experts_up = _to_device[.uint8](ctx, inputs["experts_up"])
    var experts_down = _to_device[.uint8](ctx, inputs["experts_down"])
    var out = ctx.enqueue_create_buffer[.float16](tokens * _HIDDEN)
    ctx.synchronize()

    glm53_moe_decode[_TOP_K, 10.0, 2.5](
        ctx,
        out.unsafe_ptr().as_unsafe_any_origin(),
        x.unsafe_ptr().as_unsafe_any_origin(),
        gate_weight.unsafe_ptr().as_unsafe_any_origin(),
        bias.unsafe_ptr().as_unsafe_any_origin(),
        shared_gate.unsafe_ptr().as_unsafe_any_origin(),
        shared_up.unsafe_ptr().as_unsafe_any_origin(),
        shared_down.unsafe_ptr().as_unsafe_any_origin(),
        experts_gate.unsafe_ptr().as_unsafe_any_origin(),
        experts_up.unsafe_ptr().as_unsafe_any_origin(),
        experts_down.unsafe_ptr().as_unsafe_any_origin(),
        tokens,
        _EXPERTS,
        _HIDDEN,
        _SHARED_DIM,
        _MOE_DIM,
    )
    ctx.synchronize()

    var got = golden.empty(Python.list(tokens, _HIDDEN), "float16")
    ctx.enqueue_copy(got.ctypes.data.unsafe_get_as_pointer[.float16](), out)
    ctx.synchronize()

    var np = Python.import_module("numpy")
    var peak = Float64(py=np.abs(expected).max())
    var report = golden.report(
        String(
            "glm53 moe decode T",
            tokens,
            " spread" if spread else "",
            " (selection margin ",
            Float64(py=moe.selection_margin(inputs)),
            ")",
        ),
        got,
        expected,
        _TOL * peak,
        _TOL,
    )
    print(report[1])
    return report[0].__bool__()


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_golden")
    var moe = Python.import_module("glm53_moe_golden")
    print(
        "rows per pass:",
        glm53_moe_rows_per_pass(
            DRAGONFLY_NUM_CORES,
            _EXPERTS,
            _TOP_K,
            _HIDDEN,
            _SHARED_DIM,
            _MOE_DIM,
        ),
    )
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var tokens: List[Int] = [1, 8, 20, 8, 20, 32, 128]
        var spread: List[Bool] = [
            False,
            False,
            False,
            True,
            True,
            False,
            False,
        ]
        for i in range(len(tokens)):
            if not _run_case(ctx, golden, moe, tokens[i], 701 + i, spread[i]):
                all_ok = False
    print("glm53 moe decode:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
