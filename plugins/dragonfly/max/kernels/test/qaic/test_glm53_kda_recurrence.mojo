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
# `attention.glm53.kda.recurrence` on one SoC against the numpy golden of the torch
# oracle's bounded `forget_gate` and `recurrence` (`glm53_golden.py`), at
# GLM-5.3-Flash's TP8 shape: 8 heads x 128, fp32 state `[8, 128, 128]`.
#
# Cases (seeds in `glm53_golden.KDA_CASES`): one sequence of T = 1, 64 and 2048
# tokens from row 1 of a 3-row pool, and a ragged batch of 1, 2 and 61 tokens
# from rows 2, 0 and 1. `decode_b8` is a batch-8 decode step, one token from
# each of 8 scattered rows of a 10-row pool (rows 4 and 9 untouched). The
# golden is float64 on the kernel's fp32 inputs, so the error measured is the
# kernel's fp32 arithmetic and its approximate exp.
# `ragged` and `decode_b8` run again with `a_log`,
# from the checkpoint `A_log` as `kda_decode` hands it over.
# So does `ragged` at the 16 heads of TP4 and the 64 heads of TP1,
# where each NSP holds one and four whole heads, not half of one.
# Untouched pool rows must come back bit-exact.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_kda_recurrence.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.kda_recurrence import kda_recurrence

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
# exp_approx_fp32 is within 1.05e-4: ~3 exps a step held over a few steps.
comptime _REL_RMS = 1e-3
comptime _MAX_ABS = 1e-2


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
    a_log: Bool = False
](ctx: DeviceContext, golden: PythonObject, name: String) raises -> Bool:
    var inputs: PythonObject
    match name:
        case "decode_b8":
            var lengths = Python.list()
            var slots = Python.list()
            var rows: List[Int] = [3, 7, 1, 8, 0, 5, 2, 6]
            for row in rows:
                lengths.append(1)
                slots.append(row)
            inputs = golden.kda_recurrence_case(lengths, slots, 10, 1105)
        case "ragged_h16" | "ragged_h64":
            var heads = 16 if name == "ragged_h16" else 64
            inputs = golden.kda_recurrence_case(
                Python.list(1, 2, 61),
                Python.list(2, 0, 1),
                3,
                1106,
                False,
                heads,
            )
        case _:
            inputs = golden.kda_recurrence_named(name)
    var q = inputs["q"]
    var pool = inputs["pool"]
    var num_heads = Int(py=q.shape[1])
    var head_dim = Int(py=q.shape[2])
    var batch = Int(py=inputs["state_indices"].size)

    var q_d = _to_device[.float32](ctx, q)
    var k_d = _to_device[.float32](ctx, inputs["k"])
    var v_d = _to_device[.float32](ctx, inputs["v"])
    var gate_d = _to_device[.float32](ctx, inputs["raw_gate"])
    var beta_d = _to_device[.float32](ctx, inputs["beta_logits"])
    var rate_name = String("a_log") if a_log else String("decay_rate")
    var decay_rate_d = _to_device[.float32](ctx, inputs[rate_name])
    var dt_bias_d = _to_device[.float32](ctx, inputs["dt_bias"])
    var cu_d = _to_device[.int32](ctx, inputs["cu_seqlens"])
    var pool_d = _to_device[.float32](ctx, pool)
    var idx_d = _to_device[.int32](ctx, inputs["state_indices"])
    var out_d = ctx.enqueue_create_buffer[.float32](Int(py=q.size))
    ctx.synchronize()

    kda_recurrence[a_log=a_log](
        q_d.unsafe_ptr().as_unsafe_any_origin(),
        k_d.unsafe_ptr().as_unsafe_any_origin(),
        v_d.unsafe_ptr().as_unsafe_any_origin(),
        gate_d.unsafe_ptr().as_unsafe_any_origin(),
        beta_d.unsafe_ptr().as_unsafe_any_origin(),
        decay_rate_d.unsafe_ptr().as_unsafe_any_origin(),
        dt_bias_d.unsafe_ptr().as_unsafe_any_origin(),
        cu_d.unsafe_ptr().as_unsafe_any_origin(),
        pool_d.unsafe_ptr().as_unsafe_any_origin(),
        idx_d.unsafe_ptr().as_unsafe_any_origin(),
        out_d.unsafe_ptr().as_unsafe_any_origin(),
        num_heads,
        head_dim,
        batch,
        ctx,
    )
    ctx.synchronize()

    var out = golden.empty(q.shape, "float32")
    var pool_out = golden.empty(pool.shape, "float32")
    _to_host(ctx, out_d, out)
    _to_host(ctx, pool_d, pool_out)

    var label = String(name, " a_log") if a_log else name
    var out_report = golden.rms_report(
        String("kda_recurrence ", label, " output"),
        out,
        inputs["out_ref"],
        _REL_RMS,
        _MAX_ABS,
    )
    var pool_report = golden.rms_pool_report(
        String("kda_recurrence ", label, " state_pool"),
        pool_out,
        inputs["pool_ref"],
        pool,
        inputs["state_indices"],
        _REL_RMS,
        _MAX_ABS,
    )
    print(out_report[1])
    print(pool_report[1])
    return out_report[0].__bool__() and pool_report[0].__bool__()


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_golden")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var names: List[String] = ["T1", "T64", "T2048", "ragged", "decode_b8"]
        for name in names:
            if not _run_case(ctx, golden, name):
                all_ok = False
        var a_log_names: List[String] = [
            "ragged",
            "decode_b8",
            "ragged_h16",
            "ragged_h64",
        ]
        for name in a_log_names:
            if not _run_case[a_log=True](ctx, golden, name):
                all_ok = False
    print("kda_recurrence:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
