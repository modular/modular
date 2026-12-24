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
# GLM-5.3-Flash dense absorbed MLA on one SoC against the numpy goldens in
# `glm53_golden.py`, at the TP8 shape: 8 heads, 512-wide NoPE latent, paged
# `[blocks, 1, 2 layers, 128, 1, 512]` cache written and read at layer 1,
# scattered lookup table.
#
# - `mla_store_latent`: T = 1 (on a 100-token context), 64, 2048 and a ragged
#   batch; the whole pool is compared, so rows nothing names stay bit-exact.
# - `mla_attention` decode: context 1, 64, 2048 and a ragged batch of four.
# - `mla_attention` prefill: T = 1, 64, 2048 from an empty cache, a 64-row
#   chunk on a 100-token context, and a mixed ragged batch.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_mla.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.mla import mla_attention, mla_store_latent

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _HEADS = 8
# fp16 attention output against float64: the kernels round P and accumulate
# PV through fp16 HMX/HVX tiles.
comptime _ATTN_ATOL = 1e-2
comptime _ATTN_RTOL = 1e-2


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


def _run_store(
    ctx: DeviceContext, golden: PythonObject, name: String
) raises -> Bool:
    var inputs = golden.mla_store_named(name)
    var kv = inputs["kv"]
    var pool = inputs["pool"]
    var lut = inputs["lut"]
    var kv_d = _to_device[.float16](ctx, kv)
    var gamma_d = _to_device[.float16](ctx, inputs["gamma"])
    var pool_d = _to_device[.float16](ctx, pool)
    var offsets_d = _to_device[.uint32](ctx, inputs["row_offsets"])
    var cache_d = _to_device[.uint32](ctx, inputs["cache_lengths"])
    var lut_d = _to_device[.uint32](ctx, lut)
    ctx.synchronize()

    mla_store_latent(
        kv_d.unsafe_ptr().as_unsafe_any_origin(),
        gamma_d.unsafe_ptr().as_unsafe_any_origin(),
        pool_d.unsafe_ptr().as_unsafe_any_origin(),
        offsets_d.unsafe_ptr().as_unsafe_any_origin(),
        cache_d.unsafe_ptr().as_unsafe_any_origin(),
        lut_d.unsafe_ptr().as_unsafe_any_origin(),
        Int(py=lut.shape[1]),
        Int(py=golden.MLA_LAYERS),
        Int(py=golden.MLA_LAYER),
        Int(py=inputs["cache_lengths"].size),
        Int(py=kv.shape[0]),
        Int(py=kv.shape[1]),
        Float32(Float64(py=golden.MLA_EPS)),
        ctx,
    )
    ctx.synchronize()

    var pool_out = golden.empty(pool.shape, "float16")
    _to_host(ctx, pool_d, pool_out)
    var report = golden.report(
        String("mla_store_latent ", name, " pool"),
        pool_out,
        inputs["pool_ref"],
        1.0,
        0.0,
        inputs["pool_atol"],
    )
    print(report[1])
    return report[0].__bool__()


def _run_attention(
    ctx: DeviceContext, golden: PythonObject, name: String
) raises -> Bool:
    var inputs = golden.mla_attention_named(name)
    var q = inputs["q"]
    var pool = inputs["pool"]
    var lut = inputs["lut"]
    var q_d = _to_device[.float16](ctx, q)
    var pool_d = _to_device[.float16](ctx, pool)
    var offsets_d = _to_device[.uint32](ctx, inputs["row_offsets"])
    var cache_d = _to_device[.uint32](ctx, inputs["cache_lengths"])
    var lut_d = _to_device[.uint32](ctx, lut)
    var out_d = ctx.enqueue_create_buffer[.float16](Int(py=q.size))
    ctx.synchronize()

    mla_attention[_HEADS](
        ctx,
        q_d.unsafe_ptr().as_unsafe_any_origin(),
        pool_d.unsafe_ptr().as_unsafe_any_origin(),
        out_d.unsafe_ptr().as_unsafe_any_origin(),
        offsets_d.unsafe_ptr().as_unsafe_any_origin(),
        cache_d.unsafe_ptr().as_unsafe_any_origin(),
        lut_d.unsafe_ptr().as_unsafe_any_origin(),
        Int(py=lut.shape[1]),
        Int(py=golden.MLA_LAYERS),
        UInt32(Int(py=golden.MLA_LAYER)),
        Int(py=inputs["cache_lengths"].size),
        Int(py=inputs["max_prompt_length"][0]),
        Float16(Float64(py=golden.MLA_SCALE)),
    )
    ctx.synchronize()

    var out = golden.empty(q.shape, "float16")
    _to_host(ctx, out_d, out)
    var report = golden.report(
        String("mla_attention ", name, " out_lat"),
        out,
        inputs["out_ref"],
        _ATTN_ATOL,
        _ATTN_RTOL,
    )
    print(report[1])
    return report[0].__bool__()


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_golden")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var stores: List[String] = ["T1", "T64", "T2048", "ragged"]
        for name in stores:
            if not _run_store(ctx, golden, name):
                all_ok = False
        var attentions: List[String] = [
            "decode_ctx1",
            "decode_ctx64",
            "decode_ctx2048",
            "decode_ragged",
            "prefill_T1",
            "prefill_T64",
            "prefill_T2048",
            "prefill_chunk",
            "prefill_ragged",
        ]
        for name in attentions:
            if not _run_attention(ctx, golden, name):
                all_ok = False
    print("glm53 mla:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
