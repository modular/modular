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
# `moe.glm53.decode` with the softmax router (`softmax=True`, Mistral Large
# 4) on one SoC against `ml4_moe_softmax_golden.py`, at the TP8 device shape
# (hidden 6144, 128 experts, top 4, widths 768), smallest first: prime row
# counts 1 to 131, past one pass.
#
# The repeat case launches 3 rows `MOE_SOFTMAX_REPEATS` times in one device
# context, alternating two activations through one output buffer; every
# output must be bit-identical to the first one of its activation.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_moe_softmax_decode.mojo.test
# Some row counts only: --test_env=MOE_SOFTMAX_ROWS=1,3 (0 is the repeat).

from std.os import getenv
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
comptime _HIDDEN = 6144
comptime _EXPERTS = 128
comptime _TOP_K = 4
comptime _MOE_DIM = 768
comptime _SHARED_DIM = 768
comptime _TOL = 4e-3
comptime MOE_SOFTMAX_REPEATS = 300


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](Int(py=array.size))
    ctx.enqueue_copy(buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]())
    return buffer^


struct _Case:
    var inputs: PythonObject
    var tokens: Int
    var x: DeviceBuffer[DType.float16]
    var x_alt: DeviceBuffer[DType.float16]
    var gate_weight: DeviceBuffer[DType.float16]
    var bias: DeviceBuffer[DType.float32]
    var shared_gate: DeviceBuffer[DType.uint8]
    var shared_up: DeviceBuffer[DType.uint8]
    var shared_down: DeviceBuffer[DType.uint8]
    var experts_gate: DeviceBuffer[DType.uint8]
    var experts_up: DeviceBuffer[DType.uint8]
    var experts_down: DeviceBuffer[DType.uint8]
    var out: DeviceBuffer[DType.float16]

    def __init__(
        out self, ctx: DeviceContext, moe: PythonObject, tokens: Int, seed: Int
    ) raises:
        self.inputs = moe.make_case(tokens, seed)
        self.tokens = tokens
        self.x = _to_device[.float16](ctx, self.inputs["x"])
        self.x_alt = _to_device[.float16](ctx, self.inputs["x_alt"])
        self.gate_weight = _to_device[.float16](ctx, self.inputs["gate_weight"])
        self.bias = _to_device[.float32](ctx, self.inputs["bias"])
        self.shared_gate = _to_device[.uint8](ctx, self.inputs["shared_gate"])
        self.shared_up = _to_device[.uint8](ctx, self.inputs["shared_up"])
        self.shared_down = _to_device[.uint8](ctx, self.inputs["shared_down"])
        self.experts_gate = _to_device[.uint8](ctx, self.inputs["experts_gate"])
        self.experts_up = _to_device[.uint8](ctx, self.inputs["experts_up"])
        self.experts_down = _to_device[.uint8](ctx, self.inputs["experts_down"])
        self.out = ctx.enqueue_create_buffer[.float16](tokens * _HIDDEN)
        ctx.synchronize()

    def launch(mut self, ctx: DeviceContext, alt: Bool) raises -> PythonObject:
        glm53_moe_decode[_TOP_K, 65504.0, 1.0, softmax=True](
            ctx,
            self.out.unsafe_ptr().as_unsafe_any_origin(),
            (self.x_alt if alt else self.x).unsafe_ptr().as_unsafe_any_origin(),
            self.gate_weight.unsafe_ptr().as_unsafe_any_origin(),
            self.bias.unsafe_ptr().as_unsafe_any_origin(),
            self.shared_gate.unsafe_ptr().as_unsafe_any_origin(),
            self.shared_up.unsafe_ptr().as_unsafe_any_origin(),
            self.shared_down.unsafe_ptr().as_unsafe_any_origin(),
            self.experts_gate.unsafe_ptr().as_unsafe_any_origin(),
            self.experts_up.unsafe_ptr().as_unsafe_any_origin(),
            self.experts_down.unsafe_ptr().as_unsafe_any_origin(),
            self.tokens,
            _EXPERTS,
            _HIDDEN,
            _SHARED_DIM,
            _MOE_DIM,
        )
        ctx.synchronize()
        var np = Python.import_module("numpy")
        var got = np.empty(Python.list(self.tokens, _HIDDEN), "float16")
        ctx.enqueue_copy(
            got.ctypes.data.unsafe_get_as_pointer[.float16](), self.out
        )
        ctx.synchronize()
        return got


def _run_case(
    ctx: DeviceContext, moe: PythonObject, tokens: Int, seed: Int
) raises -> Bool:
    var c = _Case(ctx, moe, tokens, seed)
    var got = c.launch(ctx, False)
    var report = moe.grade(
        c.inputs, got, None, String("moe softmax decode T", tokens), _TOL
    )
    print(report[1])
    return report[0].__bool__()


def _run_repeat(ctx: DeviceContext, moe: PythonObject) raises -> Bool:
    var c = _Case(ctx, moe, 3, 899)
    var first = c.launch(ctx, False)
    var first_alt = c.launch(ctx, True)
    var report = moe.grade(
        c.inputs, first, None, "moe softmax repeat first", _TOL
    )
    print(report[1])
    var differing = 0
    for i in range(MOE_SOFTMAX_REPEATS):
        var alt = i % 2 == 1
        var got = c.launch(ctx, alt)
        if not moe.bit_identical(got, first_alt if alt else first).__bool__():
            differing += 1
            if differing <= 3:
                print("  repeat", i, "alt" if alt else "main", "DIFFERS")
    var ok = report[0].__bool__() and differing == 0
    print(
        "moe softmax repeat: launches=",
        MOE_SOFTMAX_REPEATS + 2,
        " differing=",
        differing,
        " -> ",
        "PASS" if ok else "FAIL",
    )
    return ok


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var moe = Python.import_module("ml4_moe_softmax_golden")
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
    var rows: List[Int] = [1, 2, 3, 7, 13, 31, 61, 131, 0]
    var selected = getenv("MOE_SOFTMAX_ROWS")
    if selected:
        rows = []
        for part in selected.split(","):
            rows.append(Int(String(part)))
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        for i in range(len(rows)):
            var ok: Bool
            if rows[i] == 0:
                ok = _run_repeat(ctx, moe)
            else:
                ok = _run_case(ctx, moe, rows[i], 801 + i)
            if not ok:
                all_ok = False
    print("moe softmax decode:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
