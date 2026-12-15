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
# GLM-5.3-Flash sparse absorbed MLA (`mla_sparse_attention`) on one SoC
# against the float64 golden in `glm53_golden.py`, at the TP8 shape: 8 heads,
# 512-wide NoPE latent, paged `[blocks, 1, 2 layers, 128, 1, 512]` cache read
# at layer 1, scattered lookup table, and a `[T, 2051]` selection in the
# k-pooled indexer's packed format (512 pools of 4 in score order, the tail,
# -1).
#
# - Decode: context 2048 (every key selected) and 8192, and a ragged batch of
#   four up to 8192.
# - Prefill: T = 64 and 2048 from an empty cache (every key selected), and on
#   caches that end at 8192, and a mixed ragged batch.
#
# The every-key cases are checked against the dense kernels in
# `test_glm53_mla_sparse_dense.mojo`: one module holds only so many D = 512
# attention kernel instantiations before the device compile drops one
# ("compile offload result missing kernelId"), and the dispatch here
# instantiates five.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_mla_sparse.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.mla import mla_sparse_attention

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _HEADS = 8
# The dense test's tolerance: fp16 attention output against float64.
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


def _run_sparse(
    ctx: DeviceContext, golden: PythonObject, name: String
) raises -> Bool:
    var inputs = golden.mla_sparse_named(name)
    var q = inputs["q"]
    var lut = inputs["lut"]
    var q_d = _to_device[.float16](ctx, q)
    var pool_d = _to_device[.float16](ctx, inputs["pool"])
    var offsets_d = _to_device[.uint32](ctx, inputs["row_offsets"])
    var cache_d = _to_device[.uint32](ctx, inputs["cache_lengths"])
    var lut_d = _to_device[.uint32](ctx, lut)
    var selection_d = _to_device[.int32](ctx, inputs["selection"])
    var out_d = ctx.enqueue_create_buffer[.float16](Int(py=q.size))
    ctx.synchronize()

    var batch = Int(py=inputs["cache_lengths"].size)
    mla_sparse_attention[_HEADS](
        ctx,
        q_d.unsafe_ptr().as_unsafe_any_origin(),
        pool_d.unsafe_ptr().as_unsafe_any_origin(),
        out_d.unsafe_ptr().as_unsafe_any_origin(),
        offsets_d.unsafe_ptr().as_unsafe_any_origin(),
        cache_d.unsafe_ptr().as_unsafe_any_origin(),
        lut_d.unsafe_ptr().as_unsafe_any_origin(),
        selection_d.unsafe_ptr().as_unsafe_any_origin(),
        Int(py=lut.shape[1]),
        Int(py=golden.MLA_LAYERS),
        UInt32(Int(py=golden.MLA_LAYER)),
        batch,
        Int(py=q.shape[0]),
        Float16(Float64(py=golden.MLA_SCALE)),
    )
    ctx.synchronize()

    var out = golden.empty(q.shape, "float16")
    _to_host(ctx, out_d, out)
    var report = golden.report(
        String("mla_sparse ", name, " out_lat"),
        out,
        inputs["out_ref"],
        _ATTN_ATOL,
        _ATTN_RTOL,
    )
    var descriptors = inputs["descriptors"]
    print(
        report[1],
        " kv_descriptors_per_row(computed): mean=",
        Float64(py=descriptors.mean()),
        " max=",
        Int(py=descriptors.max()),
        " total=",
        Int(py=descriptors.sum()),
    )
    var ok = report[0].__bool__()

    return ok


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_golden")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var cases: List[String] = [
            "decode_ctx2048_all",
            "decode_ctx8192",
            "decode_ragged",
            "prefill_T64_all",
            "prefill_T64_ctx8192",
            "prefill_T2048_all",
            "prefill_T2048_ctx8192",
            "prefill_ragged",
        ]
        for name in cases:
            if not _run_sparse(ctx, golden, name):
                all_ok = False
    print("glm53 mla sparse:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
