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
# The MoE prefill bodies (`glm53_moe_prefill`, what `moe.glm53.prefill` runs)
# with the softmax router (`softmax=True`, Mistral Large 4), on one SoC
# against the float64 golden of `ml4_moe_softmax_golden.py`, at the TP8 device
# shape: hidden 6144, 128 MXFP4 experts with 768-row slices, an MXFP8 shared
# expert slice of 768, top 4, no SwiGLU clamp, `routed_scaling_factor` 1.
#
# The router's logits are HMX's fp16, so a row may select another expert set
# where its float64 selection is a near tie: the grade allows that in rows
# whose float64 margin is under 2e-3 (at most one row in fifty), reports the
# selection overlap, and grades the partial on the device's own selection.
# Values: finite and within 4e-3 * max|ref| + 4e-3 * |ref|.
#
# Cases, smallest first: the fewest rows the bodies take, then 17, 131 and
# 1031 tokens (ragged against the 128-row work tiles), each on the pipelined
# experts over the three 256-wide gate and up N tiles (`multi_n`), which must
# also match the per-tile path bit for bit; then 302 pipelined launches of 131
# rows in one context, alternating two activations, all bit-identical.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_moe_softmax_prefill.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.moe_prefill import (
    MoePrefillScratch,
    _pipeline_vtcm_bytes,
    glm53_moe_prefill,
    glm53_moe_prefill_min_rows,
)

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _HIDDEN = 6144
comptime _EXPERTS = 128
comptime _TOP_K = 4
comptime _MOE_DIM = 768
comptime _SHARED_DIM = 768
comptime _TOL = 4e-3
comptime MOE_PREFILL_REPEATS = 300


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](Int(py=array.size))
    ctx.enqueue_copy(buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]())
    ctx.synchronize()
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
    var scratch: DeviceBuffer[DType.uint8]
    var layout: MoePrefillScratch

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
        self.layout = MoePrefillScratch(
            tokens, _EXPERTS, _TOP_K, _HIDDEN, _SHARED_DIM, _MOE_DIM
        )
        self.scratch = ctx.enqueue_create_buffer[.uint8](self.layout.total)
        ctx.synchronize()

    def launch[
        multi_n: Bool
    ](mut self, ctx: DeviceContext, alt: Bool) raises -> PythonObject:
        """One launch; returns `(output, router_idx)` on the host."""
        glm53_moe_prefill[_TOP_K, 65504.0, 1.0, softmax=True, multi_n=multi_n](
            ctx,
            self.out.unsafe_ptr().as_unsafe_any_origin(),
            self.scratch.unsafe_ptr().as_unsafe_any_origin(),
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
        var scratch_h = np.zeros(Python.list(self.layout.total), "uint8")
        ctx.enqueue_copy(
            scratch_h.ctypes.data.unsafe_get_as_pointer[.uint8](), self.scratch
        )
        ctx.synchronize()
        var got_idx = (
            scratch_h[
                Python.import_module("builtins").slice(
                    self.layout.router_idx,
                    self.layout.router_idx + self.tokens * _TOP_K * 4,
                )
            ]
            .view("int32")
            .reshape(self.tokens, _TOP_K)
            .copy()
        )
        return Python.tuple(got, got_idx)


def _run_case(
    ctx: DeviceContext, moe: PythonObject, tokens: Int, seed: Int
) raises -> Bool:
    """The pipelined experts (`multi_n`) against the float64 golden, and bit
    for bit against the per-tile path (`_ffn_tile`), which they replace."""
    var c = _Case(ctx, moe, tokens, seed)
    var piped = c.launch[True](ctx, False)
    var plain = c.launch[False](ctx, False)
    var report = moe.grade(
        c.inputs,
        piped[0],
        piped[1],
        String("moe softmax prefill T", tokens),
        _TOL,
    )
    var same = (
        moe.bit_identical(piped[0], plain[0]).__bool__()
        and moe.bit_identical(piped[1], plain[1]).__bool__()
    )
    print(report[1], " pipelined vs per-tile bit-identical:", same)
    return report[0].__bool__() and same


def _run_repeat(ctx: DeviceContext, moe: PythonObject) raises -> Bool:
    var c = _Case(ctx, moe, 131, 899)
    var first = c.launch[True](ctx, False)[0]
    var first_alt = c.launch[True](ctx, True)[0]
    var differing = 0
    for i in range(MOE_PREFILL_REPEATS):
        var alt = i % 2 == 1
        var got = c.launch[True](ctx, alt)[0]
        if not moe.bit_identical(got, first_alt if alt else first).__bool__():
            differing += 1
    print(
        "moe softmax prefill repeat: launches=",
        MOE_PREFILL_REPEATS + 2,
        " differing=",
        differing,
        " -> ",
        "PASS" if differing == 0 else "FAIL",
    )
    return differing == 0


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var moe = Python.import_module("ml4_moe_softmax_golden")
    var min_rows = glm53_moe_prefill_min_rows(_EXPERTS, _TOP_K, _HIDDEN)
    print(
        "pipeline VTCM bytes:",
        _pipeline_vtcm_bytes[False, True](_HIDDEN, _MOE_DIM),
        " fewest rows:",
        min_rows,
    )
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var tokens: List[Int] = [min_rows, 17, 131, 1031]
        for i in range(len(tokens)):
            if tokens[i] < min_rows:
                continue
            if not _run_case(ctx, moe, tokens[i], 851 + i):
                all_ok = False
        if not _run_repeat(ctx, moe):
            all_ok = False
    print("moe softmax prefill:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
