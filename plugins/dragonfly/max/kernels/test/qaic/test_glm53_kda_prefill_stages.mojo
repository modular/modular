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
# The KDA prefill bodies that fold the layer's pointwise ops, on one SoC
# against float64 numpy goldens (`glm53_golden.py`), at GLM-5.3-Flash's TP8
# shape (8 heads of 128, 3072 conv channels):
#
# * `kda_conv1d_fused`: the conv over the fp16 q, k and v outputs (no concat,
#   no fp32 cast), storing `silu(conv)`. Conv state exact; output graded on
#   relative RMS error, since `silu` uses `exp_approx_fp32`.
# * `kda_chunk[gate_dtype=float16]`: the chunked delta rule over fp16 `raw_gate`
#   and `beta_logits` (no casts), graded as `test_glm53_kda_chunk`.
# * `kda_gated_norm`: `o_norm` times `sigmoid(out_gate)` to fp16 over a batch of
#   tokens.
#
# Cases: 128 and 1024 tokens, and a ragged batch of 17, 500 and 507 tokens in
# a permuted pool (the norm: 1, 128, 517 and 1024 tokens). Pool rows no
# sequence names must come back bit-exact.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_kda_prefill_stages.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.kda_chunk import kda_chunk
from builtin_kernels.qaic.glm53.kda_conv import kda_conv1d_fused
from builtin_kernels.qaic.glm53.kda_gated_norm import kda_gated_norm

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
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


def _conv_case(
    ctx: DeviceContext, golden: PythonObject, name: String
) raises -> Bool:
    var inputs = golden.kda_stage_conv_named(name)
    var total_tokens = Int(py=inputs["q"].shape[0])
    var channels = 3 * Int(py=inputs["q"].shape[1])
    var batch = Int(py=inputs["slot_idx"].size)
    var q_d = _to_device[.float16](ctx, inputs["q"])
    var k_d = _to_device[.float16](ctx, inputs["k"])
    var v_d = _to_device[.float16](ctx, inputs["v"])
    var weight_d = _to_device[.float32](ctx, inputs["weight"])
    var pool_d = _to_device[.float32](ctx, inputs["pool"])
    var slot_d = _to_device[.uint32](ctx, inputs["slot_idx"])
    var offsets_d = _to_device[.uint32](ctx, inputs["row_offsets"])
    var out_d = ctx.enqueue_create_buffer[.float32](total_tokens * channels)
    ctx.synchronize()

    kda_conv1d_fused(
        q_d.unsafe_ptr().as_unsafe_any_origin(),
        k_d.unsafe_ptr().as_unsafe_any_origin(),
        v_d.unsafe_ptr().as_unsafe_any_origin(),
        weight_d.unsafe_ptr().as_unsafe_any_origin(),
        pool_d.unsafe_ptr().as_unsafe_any_origin(),
        slot_d.unsafe_ptr().as_unsafe_any_origin(),
        offsets_d.unsafe_ptr().as_unsafe_any_origin(),
        out_d.unsafe_ptr().as_unsafe_any_origin(),
        channels,
        batch,
        ctx,
    )
    ctx.synchronize()

    var out = golden.empty([total_tokens, channels], "float32")
    var pool_out = golden.empty(inputs["pool"].shape, "float32")
    _to_host(ctx, out_d, out)
    _to_host(ctx, pool_d, pool_out)
    var out_report = golden.rms_report(
        String("kda_conv1d_fused ", name, " silu(conv)"),
        out,
        inputs["out_ref"],
        golden.STAGE_CONV_REL_RMS_TOL,
        golden.STAGE_CONV_MAX_ABS_TOL,
    )
    var pool_report = golden.report(
        String("kda_conv1d_fused ", name, " conv_state"),
        pool_out,
        inputs["pool_ref"],
        0.0,
        0.0,
    )
    print(out_report[1])
    print(pool_report[1])
    return out_report[0].__bool__() and pool_report[0].__bool__()


def _chunk_case(
    ctx: DeviceContext, golden: PythonObject, name: String
) raises -> Bool:
    var inputs = golden.kda_stage_chunk_named(name)
    var num_heads = Int(py=inputs["q"].shape[1])
    var head_dim = Int(py=inputs["q"].shape[2])
    var batch = Int(py=inputs["state_indices"].size)
    var q_d = _to_device[.float32](ctx, inputs["q"])
    var k_d = _to_device[.float32](ctx, inputs["k"])
    var v_d = _to_device[.float32](ctx, inputs["v"])
    var gate_d = _to_device[.float16](ctx, inputs["raw_gate"])
    var beta_d = _to_device[.float16](ctx, inputs["beta_logits"])
    var decay_d = _to_device[.float32](ctx, inputs["decay_rate"])
    var dt_d = _to_device[.float32](ctx, inputs["dt_bias"])
    var cu_d = _to_device[.int32](ctx, inputs["cu_seqlens"])
    var idx_d = _to_device[.int32](ctx, inputs["state_indices"])
    var pool_d = _to_device[.float32](ctx, inputs["pool"])
    var out_d = ctx.enqueue_create_buffer[.float32](Int(py=inputs["q"].size))
    ctx.synchronize()

    kda_chunk[gate_dtype=DType.float16](
        q_d.unsafe_ptr().as_unsafe_any_origin(),
        k_d.unsafe_ptr().as_unsafe_any_origin(),
        v_d.unsafe_ptr().as_unsafe_any_origin(),
        gate_d.unsafe_ptr().as_unsafe_any_origin(),
        beta_d.unsafe_ptr().as_unsafe_any_origin(),
        decay_d.unsafe_ptr().as_unsafe_any_origin(),
        dt_d.unsafe_ptr().as_unsafe_any_origin(),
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

    var out = golden.empty(inputs["q"].shape, "float32")
    var pool_out = golden.empty(inputs["pool"].shape, "float32")
    _to_host(ctx, out_d, out)
    _to_host(ctx, pool_d, pool_out)
    var out_report = golden.chunk_report(
        String("kda_chunk fp16 gates ", name, " output"),
        out,
        inputs["out_ref"],
    )
    var pool_report = golden.chunk_pool_report(
        String("kda_chunk fp16 gates ", name, " state"),
        pool_out,
        inputs["pool_ref"],
        inputs["pool"],
        inputs["state_indices"],
    )
    print(out_report[1])
    print(pool_report[1])
    return out_report[0].__bool__() and pool_report[0].__bool__()


def _norm_case(
    ctx: DeviceContext, golden: PythonObject, name: String
) raises -> Bool:
    var inputs = golden.kda_stage_norm_named(name)
    var tokens = Int(py=inputs["values"].shape[0])
    var head_dim = Int(py=inputs["weight"].size)
    var num_heads = Int(py=inputs["values"].shape[1]) // head_dim
    var values_d = _to_device[.float32](ctx, inputs["values"])
    var gate_d = _to_device[.float16](ctx, inputs["gate"])
    var weight_d = _to_device[.float32](ctx, inputs["weight"])
    var out_d = ctx.enqueue_create_buffer[.float16](
        tokens * num_heads * head_dim
    )
    ctx.synchronize()

    kda_gated_norm(
        values_d.unsafe_ptr().as_unsafe_any_origin(),
        gate_d.unsafe_ptr().as_unsafe_any_origin(),
        weight_d.unsafe_ptr().as_unsafe_any_origin(),
        out_d.unsafe_ptr().as_unsafe_any_origin(),
        tokens,
        num_heads,
        head_dim,
        _EPS,
        ctx,
    )
    ctx.synchronize()

    var out = golden.empty([tokens, num_heads * head_dim], "float16")
    _to_host(ctx, out_d, out)
    var report = golden.rms_report(
        String("kda_gated_norm ", name),
        out,
        inputs["out_ref"],
        golden.STAGE_NORM_REL_RMS_TOL,
        golden.STAGE_NORM_MAX_ABS_TOL,
    )
    print(report[1])
    return report[0].__bool__()


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_golden")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var names: List[String] = ["T128", "T1024", "ragged"]
        for name in names:
            if not _conv_case(ctx, golden, name):
                all_ok = False
            if not _chunk_case(ctx, golden, name):
                all_ok = False
        var norm_names: List[String] = ["T1", "T128", "T517", "T1024"]
        for name in norm_names:
            if not _norm_case(ctx, golden, name):
                all_ok = False
    print("kda_prefill_stages:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
