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
# `moe.glm53.decode` with the `sqrtsoftplus` router on one SoC against the
# float64 golden of `moe_sqrt_softplus_golden.py`, at the DeepSeek-V4.1-Flash
# TP8 device shape: hidden 5120, 384 MXFP4 experts with 288-row slices (the
# down grids pad K from 288 to 384), an MXFP8 shared expert slice of 288,
# top 6, `swiglu_limit` 10, `routed_scaling_factor` 1.5, with the static
# widths the op passes.
#
# Cases, smallest first: 1, 2, 3, 7, 13 and 24 rows (decode), then 31 and 61
# rows, which take more than one pass of the op's phases on aic100. Pass:
# every output finite and within 4e-3 * max|ref| + 4e-3 * |ref| of the
# reference, and no row's float64 selection margin under the fp32 router's
# error (so the reference's selection is the device's).
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_moe_sqrt_softplus_decode.mojo.test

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
comptime _HIDDEN = 5120
comptime _EXPERTS = 384
comptime _TOP_K = 6
comptime _MOE_DIM = 288
comptime _SHARED_DIM = 288
comptime _TOL = 4e-3


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](Int(py=array.size))
    ctx.enqueue_copy(buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]())
    return buffer^


def _run_case(
    ctx: DeviceContext, moe: PythonObject, tokens: Int, seed: Int
) raises -> Bool:
    var inputs = moe.make_case(tokens, seed)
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

    glm53_moe_decode[
        _TOP_K,
        10.0,
        1.5,
        sqrt_softplus=True,
        static_inter=_SHARED_DIM,
        static_moe_dim=_MOE_DIM,
    ](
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

    var np = Python.import_module("numpy")
    var got = np.empty(Python.list(tokens, _HIDDEN), "float16")
    ctx.enqueue_copy(got.ctypes.data.unsafe_get_as_pointer[.float16](), out)
    ctx.synchronize()

    var margin = Float64(py=moe.selection_margins(inputs).min())
    var report = moe.grade(
        inputs,
        got,
        None,
        String("moe sqrtsoftplus decode T", tokens),
        _TOL,
    )
    print(report[1], " smallest selection margin", margin)
    return report[0].__bool__()


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var moe = Python.import_module("moe_sqrt_softplus_golden")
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
        var tokens: List[Int] = [1, 2, 3, 7, 13, 24, 31, 61]
        for i in range(len(tokens)):
            if not _run_case(ctx, moe, tokens[i], 901 + i):
                all_ok = False
    print("moe sqrtsoftplus decode:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
