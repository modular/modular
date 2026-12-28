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
# The MoE prefill bodies (`glm53/moe_prefill.mojo`) on one SoC at the
# GLM-5.3-Flash TP8 device shape (hidden 4096, 288 MXFP4 experts with 256-row
# slices, an MXFP8 shared expert slice of 256, top 8, `swiglu_limit` 10,
# `routed_scaling_factor` 2.5; the checkpoint's `tp_manifest.json` rank shapes).
#
# Each case runs `glm53_moe_prefill` and grades
#  0. the router against float64: its logits are HMX's fp16, so its scores
#     are within 2e-3 and a row may select another expert set only where the
#     float64 selection is a near tie (`prefill_router_report`),
#  1. the layer partial of the rows that select the float64 set against the
#     float64 golden of `glm53_moe_golden.py` (the decode test's tolerance:
#     4e-3 * max|ref| + 4e-3 * |ref|),
#  2. the same rows against `moe.glm53.decode` (several passes at these rows),
#  3. the body's activated rows within one fp16 ulp of the clamped SwiGLU of the
#     separate ops' gate and up products (`matmul.grouped.ragged.mxfp4` over
#     the body's own expert-order rows, `matmul.mxfp8` for the shared
#     expert), and its down products bit for bit against the same ops over the
#     body's activated rows.
#
# Cases: one row, 17, 128, 1024 and 1031 tokens with the experts spread over
# the router's range (about 28 rows an expert at 1024), 1024 and 1031 with the
# checkpoint's correction bias (a few hot experts hold most rows, so a hot
# expert takes several work tiles and most experts none), and 17 + 500 + 507
# + 7 tokens of a ragged batch (the MoE holds no per-sequence state, so only
# the row count matters).
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_moe_prefill_bodies.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.moe_decode import glm53_moe_decode
from builtin_kernels.qaic.glm53.moe_prefill import (
    MoePrefillScratch,
    glm53_moe_prefill,
)
from builtin_kernels.qaic.grouped_matmul_ragged.grouped_matmul_ragged_kernel import (
    _GROUPED_NUM_CORES,
    _GROUPED_SCHED_MC,
    grouped_matmul_ragged_dispatch,
)
from builtin_kernels.qaic.matmul.adapter import matmul
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _HIDDEN = 4096
comptime _EXPERTS = 288
comptime _TOP_K = 8
comptime _MOE_DIM = 256
comptime _SHARED_DIM = 256
comptime _TOL = 4e-3


def _identity_epilogue[
    w: SIMDLength, ot: DType
](row: Int, col: Int, val: SIMD[ot, w]) -> SIMD[ot, w]:
    return val


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](Int(py=array.size))
    ctx.enqueue_copy(buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]())
    return buffer^


def _grouped(
    ctx: DeviceContext,
    a: Pointer[Float16, MutUnsafeAnyOrigin],
    b: Pointer[UInt8, MutUnsafeAnyOrigin],
    c: Pointer[Float16, MutUnsafeAnyOrigin],
    starts: Pointer[UInt32, MutUnsafeAnyOrigin],
    ids: Pointer[Int32, MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
) raises:
    grouped_matmul_ragged_dispatch[
        DType.float16,
        sched_mc=_GROUPED_SCHED_MC,
        num_cores=_GROUPED_NUM_CORES,
        b_form="mxfp4",
    ](
        ctx,
        a,
        b.unsafe_bitcast[Float16](),
        c,
        starts,
        ids,
        _EXPERTS,
        K,
        N,
        _identity_epilogue,
    )


def _run_case(
    ctx: DeviceContext,
    np: PythonObject,
    golden: PythonObject,
    moe: PythonObject,
    tokens: Int,
    seed: Int,
    spread: Bool,
    label: String,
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
    var out_decode = ctx.enqueue_create_buffer[.float16](tokens * _HIDDEN)
    var layout = MoePrefillScratch(
        tokens, _EXPERTS, _TOP_K, _HIDDEN, _SHARED_DIM, _MOE_DIM
    )
    var scratch = ctx.enqueue_create_buffer[.uint8](layout.total)
    ctx.synchronize()

    var x_p = x.unsafe_ptr().as_unsafe_any_origin()
    var gw_p = gate_weight.unsafe_ptr().as_unsafe_any_origin()
    var bias_p = bias.unsafe_ptr().as_unsafe_any_origin()
    var sg_p = shared_gate.unsafe_ptr().as_unsafe_any_origin()
    var su_p = shared_up.unsafe_ptr().as_unsafe_any_origin()
    var sd_p = shared_down.unsafe_ptr().as_unsafe_any_origin()
    var eg_p = experts_gate.unsafe_ptr().as_unsafe_any_origin()
    var eu_p = experts_up.unsafe_ptr().as_unsafe_any_origin()
    var ed_p = experts_down.unsafe_ptr().as_unsafe_any_origin()
    var scratch_p = scratch.unsafe_ptr().as_unsafe_any_origin()

    glm53_moe_prefill[_TOP_K, 10.0, 2.5](
        ctx,
        out.unsafe_ptr().as_unsafe_any_origin(),
        scratch_p,
        x_p,
        gw_p,
        bias_p,
        sg_p,
        su_p,
        sd_p,
        eg_p,
        eu_p,
        ed_p,
        tokens,
        _EXPERTS,
        _HIDDEN,
        _SHARED_DIM,
        _MOE_DIM,
    )
    ctx.synchronize()
    var got = golden.empty(Python.list(tokens, _HIDDEN), "float16")
    ctx.enqueue_copy(got.ctypes.data.unsafe_get_as_pointer[.float16](), out)
    var scratch_h = np.zeros(Python.list(layout.total), "uint8")
    ctx.enqueue_copy(
        scratch_h.ctypes.data.unsafe_get_as_pointer[.uint8](), scratch
    )
    ctx.synchronize()
    var router = moe.prefill_router_report(
        inputs, scratch_h, layout.scores, layout.router_idx
    )
    print(router[1])
    var same = router[2]

    glm53_moe_decode[_TOP_K, 10.0, 2.5](
        ctx,
        out_decode.unsafe_ptr().as_unsafe_any_origin(),
        x_p,
        gw_p,
        bias_p,
        sg_p,
        su_p,
        sd_p,
        eg_p,
        eu_p,
        ed_p,
        tokens,
        _EXPERTS,
        _HIDDEN,
        _SHARED_DIM,
        _MOE_DIM,
    )
    ctx.synchronize()
    var got_decode = golden.empty(Python.list(tokens, _HIDDEN), "float16")
    ctx.enqueue_copy(
        got_decode.ctypes.data.unsafe_get_as_pointer[.float16](), out_decode
    )
    ctx.synchronize()

    var peak = Float64(py=np.abs(expected).max())
    var name = String(
        "glm53 moe prefill ",
        label,
        " T",
        tokens,
        " (selection margin ",
        Float64(py=moe.selection_margin(inputs)),
        ")",
    )
    var report = golden.report(
        name, got[same], expected[same], _TOL * peak, _TOL
    )
    print(report[1])
    var ok = report[0].__bool__() and router[0].__bool__()

    # The body against the decode op: the same layer partial by a different
    # route (HVX GEMVs in passes), so they agree to the golden's tolerance.
    var versus = golden.report(
        String("  body vs moe.glm53.decode T", tokens),
        got[same],
        got_decode[same],
        _TOL * peak,
        _TOL,
    )
    print(versus[1])
    if not versus[0].__bool__():
        ok = False

    # The body's stages against the separate ops' products on its operands.
    var total = tokens * _TOP_K
    var starts = scratch_p.unsafe_offset(layout.expert_start).unsafe_bitcast[
        UInt32
    ]()
    var ids = scratch_p.unsafe_offset(layout.expert_ids).unsafe_bitcast[Int32]()
    var expert_in = scratch_p.unsafe_offset(layout.expert_in).unsafe_bitcast[
        Float16
    ]()
    var act = scratch_p.unsafe_offset(layout.act).unsafe_bitcast[Float16]()
    var act_shared = act.unsafe_offset(total * _MOE_DIM)
    var shared_rows = scratch_p.unsafe_offset(layout.shared).unsafe_bitcast[
        Float16
    ]()
    var g_dev = ctx.enqueue_create_buffer[.float16](total * _MOE_DIM)
    var u_dev = ctx.enqueue_create_buffer[.float16](total * _MOE_DIM)
    var d_dev = ctx.enqueue_create_buffer[.float16](total * _HIDDEN)
    var sg_dev = ctx.enqueue_create_buffer[.float16](tokens * _SHARED_DIM)
    var su_dev = ctx.enqueue_create_buffer[.float16](tokens * _SHARED_DIM)
    var sd_dev = ctx.enqueue_create_buffer[.float16](tokens * _HIDDEN)
    ctx.synchronize()
    _grouped(
        ctx,
        expert_in,
        eg_p,
        g_dev.unsafe_ptr().as_unsafe_any_origin(),
        starts,
        ids,
        _HIDDEN,
        _MOE_DIM,
    )
    _grouped(
        ctx,
        expert_in,
        eu_p,
        u_dev.unsafe_ptr().as_unsafe_any_origin(),
        starts,
        ids,
        _HIDDEN,
        _MOE_DIM,
    )
    _grouped(
        ctx,
        act,
        ed_p,
        d_dev.unsafe_ptr().as_unsafe_any_origin(),
        starts,
        ids,
        _MOE_DIM,
        _HIDDEN,
    )
    matmul[DRAGONFLY_NUM_CORES, b_transposed=True, b_mxfp8=True](
        sg_dev.unsafe_ptr().as_unsafe_any_origin(),
        x_p,
        sg_p.unsafe_bitcast[Float16](),
        Int32(tokens),
        Int32(_HIDDEN),
        Int32(_SHARED_DIM),
        ctx,
    )
    matmul[DRAGONFLY_NUM_CORES, b_transposed=True, b_mxfp8=True](
        su_dev.unsafe_ptr().as_unsafe_any_origin(),
        x_p,
        su_p.unsafe_bitcast[Float16](),
        Int32(tokens),
        Int32(_HIDDEN),
        Int32(_SHARED_DIM),
        ctx,
    )
    matmul[DRAGONFLY_NUM_CORES, b_transposed=True, b_mxfp8=True](
        sd_dev.unsafe_ptr().as_unsafe_any_origin(),
        act_shared,
        sd_p.unsafe_bitcast[Float16](),
        Int32(tokens),
        Int32(_SHARED_DIM),
        Int32(_HIDDEN),
        ctx,
    )
    ctx.synchronize()

    var g_h = golden.empty(Python.list(total, _MOE_DIM), "float16")
    var u_h = golden.empty(Python.list(total, _MOE_DIM), "float16")
    var d_h = golden.empty(Python.list(total, _HIDDEN), "float16")
    var sg_h = golden.empty(Python.list(tokens, _SHARED_DIM), "float16")
    var su_h = golden.empty(Python.list(tokens, _SHARED_DIM), "float16")
    var sd_h = golden.empty(Python.list(tokens, _HIDDEN), "float16")
    ctx.enqueue_copy(g_h.ctypes.data.unsafe_get_as_pointer[.float16](), g_dev)
    ctx.enqueue_copy(u_h.ctypes.data.unsafe_get_as_pointer[.float16](), u_dev)
    ctx.enqueue_copy(d_h.ctypes.data.unsafe_get_as_pointer[.float16](), d_dev)
    ctx.enqueue_copy(sg_h.ctypes.data.unsafe_get_as_pointer[.float16](), sg_dev)
    ctx.enqueue_copy(su_h.ctypes.data.unsafe_get_as_pointer[.float16](), su_dev)
    ctx.enqueue_copy(sd_h.ctypes.data.unsafe_get_as_pointer[.float16](), sd_dev)
    ctx.synchronize()
    var chain = moe.prefill_chain_report(
        tokens,
        scratch_h,
        layout.act,
        layout.partials,
        layout.shared,
        g_h,
        u_h,
        d_h,
        sg_h,
        su_h,
        sd_h,
        tokens > 8,
        inputs,
    )
    print(chain[1])
    if not chain[0].__bool__():
        ok = False
    return ok


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var np = Python.import_module("numpy")
    var golden = Python.import_module("glm53_golden")
    var moe = Python.import_module("glm53_moe_golden")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var tokens: List[Int] = [1, 17, 128, 1024, 1031, 1024, 1031, 1031]
        var spread: List[Bool] = [
            True,
            True,
            True,
            True,
            True,
            False,
            False,
            False,
        ]
        var label: List[String] = [
            "spread",
            "spread",
            "spread",
            "spread",
            "spread",
            "hot",
            "hot",
            "ragged 17+500+507+7 rows, hot",
        ]
        for i in range(len(tokens)):
            if not _run_case(
                ctx,
                np,
                golden,
                moe,
                tokens[i],
                801 + i,
                spread[i],
                label[i],
            ):
                all_ok = False
    print("glm53 moe prefill bodies:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
