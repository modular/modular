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
# with the `sqrtsoftplus` router and one N tile for the gate and up products,
# on one SoC against the float64 golden of `moe_sqrt_softplus_golden.py`, at
# the DeepSeek-V4.1-Flash TP8 device shape: hidden 5120, 384 MXFP4 experts
# with 288-row slices (not a multiple of the matmul's 64-wide SwiGLU store
# nor of the 128-K chunk), an MXFP8 shared expert slice of 288, top 6,
# `swiglu_limit` 10, `routed_scaling_factor` 1.5.
#
# The router's logits are HMX's fp16, so a row may select another expert set
# where its float64 selection is a near tie: the grade allows that in rows
# whose float64 margin is under 2e-3 (at most one row in fifty), reports the
# selection overlap, and grades the partial on the device's own selection.
# Values: finite and within 4e-3 * max|ref| + 4e-3 * |ref|.
#
# Cases, smallest first: the fewest rows the bodies take, then 17, 131 and
# 1031 tokens (ragged against the 128-row work tiles).
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_moe_sqrt_softplus_prefill.mojo.test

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
    var np = Python.import_module("numpy")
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
    var layout = MoePrefillScratch(
        tokens, _EXPERTS, _TOP_K, _HIDDEN, _SHARED_DIM, _MOE_DIM
    )
    var scratch = ctx.enqueue_create_buffer[.uint8](layout.total)
    ctx.synchronize()

    glm53_moe_prefill[_TOP_K, 10.0, 1.5, sqrt_softplus=True, one_n_tile=True](
        ctx,
        out.unsafe_ptr().as_unsafe_any_origin(),
        scratch.unsafe_ptr().as_unsafe_any_origin(),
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

    var got = np.empty(Python.list(tokens, _HIDDEN), "float16")
    ctx.enqueue_copy(got.ctypes.data.unsafe_get_as_pointer[.float16](), out)
    var scratch_h = np.zeros(Python.list(layout.total), "uint8")
    ctx.enqueue_copy(
        scratch_h.ctypes.data.unsafe_get_as_pointer[.uint8](), scratch
    )
    ctx.synchronize()
    var got_idx = (
        scratch_h[
            Python.import_module("builtins").slice(
                layout.router_idx, layout.router_idx + tokens * _TOP_K * 4
            )
        ]
        .view("int32")
        .reshape(tokens, _TOP_K)
    )
    var report = moe.grade(
        inputs,
        got,
        got_idx,
        String("moe sqrtsoftplus prefill T", tokens),
        _TOL,
    )
    print(report[1])
    return report[0].__bool__()


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var moe = Python.import_module("moe_sqrt_softplus_golden")
    var min_rows = glm53_moe_prefill_min_rows(_EXPERTS, _TOP_K, _HIDDEN)
    print(
        "pipeline VTCM bytes:",
        _pipeline_vtcm_bytes[True](_HIDDEN, _MOE_DIM),
        " fewest rows:",
        min_rows,
    )
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var tokens: List[Int] = [min_rows, 17, 131, 1031]
        for i in range(len(tokens)):
            if tokens[i] < min_rows:
                continue
            if not _run_case(ctx, moe, tokens[i], 951 + i):
                all_ok = False
    print("moe sqrtsoftplus prefill:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
