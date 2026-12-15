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
# `attention.glm53.kda.decode_core` on one SoC against the numpy golden chaining the
# torch oracle's `causal_conv1d`, `silu`, bounded `forget_gate`, `recurrence`
# and the layer's gated RMS norm (`glm53_golden.kda_decode_core_case`), at
# GLM-5.3-Flash's TP8 shape: 8 heads x 128, 3072 conv channels.
#
# Cases: decode batches of 1, 8 and 20 tokens from distinct, unsorted pool
# rows with untouched rows between them, on all of the target's cores. Two
# more runs cover the other core mappings on the same device: batch 8 on 4
# cores (two heads a core, as on AI200) and batch 20 on 1 core (every head,
# in several VTCM-sized sequence groups).
#
# Checked: the fp16 output, the conv pool (bit-exact: the new window is a
# copy) and the recurrent state pool; rows no sequence names must come back
# bit-exact. The golden is float64 on the kernel's inputs, so the error is
# the kernel's fp32 arithmetic, its approximate exp and the fp16 output.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_kda_decode_core.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.kda_decode_core import kda_decode_core
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
# The recurrence's bounds (exp_approx_fp32 within 1.05e-4) plus the fp16
# rounding of the output, 4.9e-4 relative.
comptime _REL_RMS = 2e-3
comptime _MAX_ABS = 1e-2
comptime _EPS: Float32 = 1e-5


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
    num_cores: Int
](ctx: DeviceContext, golden: PythonObject, name: String) raises -> Bool:
    var inputs = golden.kda_decode_core_named(name)
    var label = String("kda_decode_core ", name, " cores=", num_cores)
    var q = inputs["q"]
    var conv_pool = inputs["conv_pool"]
    var state_pool = inputs["state_pool"]
    var num_heads = Int(py=inputs["decay_rate"].size)
    var head_dim = Int(py=inputs["norm_weight"].size)
    var batch = Int(py=inputs["slot_idx"].size)

    var q_d = _to_device[.float16](ctx, q)
    var k_d = _to_device[.float16](ctx, inputs["k"])
    var v_d = _to_device[.float16](ctx, inputs["v"])
    var gate_d = _to_device[.float16](ctx, inputs["raw_gate"])
    var beta_d = _to_device[.float16](ctx, inputs["beta_logits"])
    var out_gate_d = _to_device[.float16](ctx, inputs["out_gate"])
    var weight_d = _to_device[.float32](ctx, inputs["conv_weight"])
    var decay_rate_d = _to_device[.float32](ctx, inputs["decay_rate"])
    var dt_bias_d = _to_device[.float32](ctx, inputs["dt_bias"])
    var norm_weight_d = _to_device[.float32](ctx, inputs["norm_weight"])
    var conv_pool_d = _to_device[.float32](ctx, conv_pool)
    var state_pool_d = _to_device[.float32](ctx, state_pool)
    var slot_d = _to_device[.uint32](ctx, inputs["slot_idx"])
    var out_d = ctx.enqueue_create_buffer[.float16](Int(py=q.size))
    ctx.synchronize()

    kda_decode_core[num_cores](
        q_d.unsafe_ptr().as_unsafe_any_origin(),
        k_d.unsafe_ptr().as_unsafe_any_origin(),
        v_d.unsafe_ptr().as_unsafe_any_origin(),
        gate_d.unsafe_ptr().as_unsafe_any_origin(),
        beta_d.unsafe_ptr().as_unsafe_any_origin(),
        out_gate_d.unsafe_ptr().as_unsafe_any_origin(),
        weight_d.unsafe_ptr().as_unsafe_any_origin(),
        decay_rate_d.unsafe_ptr().as_unsafe_any_origin(),
        dt_bias_d.unsafe_ptr().as_unsafe_any_origin(),
        norm_weight_d.unsafe_ptr().as_unsafe_any_origin(),
        conv_pool_d.unsafe_ptr().as_unsafe_any_origin(),
        state_pool_d.unsafe_ptr().as_unsafe_any_origin(),
        slot_d.unsafe_ptr().as_unsafe_any_origin(),
        out_d.unsafe_ptr().as_unsafe_any_origin(),
        num_heads,
        head_dim,
        batch,
        _EPS,
        ctx,
    )
    ctx.synchronize()

    var out = golden.empty(q.shape, "float16")
    var conv_pool_out = golden.empty(conv_pool.shape, "float32")
    var state_pool_out = golden.empty(state_pool.shape, "float32")
    _to_host(ctx, out_d, out)
    _to_host(ctx, conv_pool_d, conv_pool_out)
    _to_host(ctx, state_pool_d, state_pool_out)

    var out_report = golden.rms_report(
        String(label, " output"), out, inputs["out_ref"], _REL_RMS, _MAX_ABS
    )
    var conv_report = golden.report(
        String(label, " conv_pool"),
        conv_pool_out,
        inputs["conv_pool_ref"],
        0.0,
        0.0,
    )
    var state_report = golden.rms_pool_report(
        String(label, " state_pool"),
        state_pool_out,
        inputs["state_pool_ref"],
        state_pool,
        inputs["slot_idx"],
        1e-3,
        1e-2,
    )
    print(out_report[1])
    print(conv_report[1])
    print(state_report[1])
    return (
        out_report[0].__bool__()
        and conv_report[0].__bool__()
        and state_report[0].__bool__()
    )


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_golden")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var names: List[String] = ["b1", "b8", "b20"]
        for name in names:
            if not _run_case[DRAGONFLY_NUM_CORES](ctx, golden, name):
                all_ok = False
        if not _run_case[4](ctx, golden, "b8"):
            all_ok = False
        if not _run_case[1](ctx, golden, "b20"):
            all_ok = False
    print("kda_decode_core:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
