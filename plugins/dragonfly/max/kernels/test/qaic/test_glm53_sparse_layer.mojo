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
# One GLM-5.3-Flash sparse layer end to end on one SoC at context 8192: the
# k-pooled indexer (option D) builds its index cache over chunked prefill to
# 8189 tokens and three decode steps to 8192, and on the last prefill chunk
# and each decode step its `[T, 2051]` selection drives sparse absorbed MLA
# (`mla_sparse_attention`, TP8: 8 heads, 512-wide latent). The output is
# checked in `glm53_indexer_golden.py` (`LayerCase`) against float64
# attention over the device's selection and over the float reference
# indexer's selection (the torch reference's dense-mask path).
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_sparse_layer.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.mla import mla_sparse_attention
from builtin_kernels.qaic.glm53.indexer import (
    F32Ptr,
    GLM53_INDEX_POOL_TOPK,
    GLM53_INDEX_SELECTION_WIDTH,
    glm53_index_mnp,
    glm53_index_score_topk,
    glm53_kpool_compress,
    glm53_kpool_expand_topk,
    glm53_kpool_ring_close,
    glm53_kpool_seed_tail,
    glm53_store_pooled,
)

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](max(Int(py=array.size), 1))
    if Int(py=array.size) > 0:
        ctx.enqueue_copy(
            buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]()
        )
    return buffer^


def _to_host[
    dtype: DType
](ctx: DeviceContext, buffer: DeviceBuffer[dtype], array: PythonObject) raises:
    ctx.enqueue_copy(array.ctypes.data.unsafe_get_as_pointer[dtype](), buffer)
    ctx.synchronize()


def _run_layer(ctx: DeviceContext, golden: PythonObject) raises -> Bool:
    var layer_case = golden.layer_case()
    var c = layer_case.ix
    var mla = layer_case.mla
    var mla_pool_d = _to_device[.float16](ctx, layer_case.pool)
    var batch = Int(py=c.batch)
    var layers = Int(py=golden.LAYERS)
    var layer = Int(py=golden.LAYER)
    var bufs = golden.cache_buffers(c)
    var codes = bufs[0]
    var scales = bufs[1]
    var codes_d = _to_device[.int8](ctx, codes)
    var scales_d = _to_device[.float16](ctx, scales)
    var tail_d = _to_device[.float16](ctx, bufs[2])
    var lut_d = _to_device[.uint32](ctx, c.lut)
    var slots_d = _to_device[.uint32](ctx, c.slots)
    var ape_d = _to_device[.float32](ctx, c.ape)
    var max_pages = Int(py=c.lut.shape[1])
    for s in range(Int(py=c.nsteps)):
        var st = c.step(s)
        var total = Int(py=st["total"])
        var k_d = _to_device[.float16](ctx, st["k"])
        var gate_d = _to_device[.float16](ctx, st["gate"])
        var q_d = _to_device[.float16](ctx, st["q"])
        var qs_d = _to_device[.float32](ctx, st["qs"])
        var iro_d = _to_device[.uint32](ctx, st["row_offsets"])
        var cl_d = _to_device[.uint32](ctx, st["cache_lengths"])
        var pro_d = _to_device[.uint32](ctx, st["pool_row_offsets"])
        var ring_off_d = _to_device[.uint32](ctx, st["ring_offsets"])
        var first_d = _to_device[.int32](ctx, st["first_pool"])
        var num_pools = Int(py=st["num_pools"])
        var max_q = Int(py=st["max_seqlen_q"])
        var max_cache = Int(py=st["max_cache_length"])
        var ring_pooled = golden.buf(batch, 128, "float16")
        var closed = golden.buf(batch, 1, "int32")
        var compressed = golden.buf(num_pools, 128, "float16")
        var selection = golden.buf(total, GLM53_INDEX_SELECTION_WIDTH, "int32")
        var mnp = glm53_index_mnp((max_cache + max_q) // 4)
        var scores = golden.buf(total, mnp, "float32")
        var ring_pooled_d = _to_device[.float16](ctx, ring_pooled)
        var closed_d = _to_device[.int32](ctx, closed)
        var compressed_d = _to_device[.float16](ctx, compressed)
        var pool_ids_d = ctx.enqueue_create_buffer[.int32](
            total * GLM53_INDEX_POOL_TOPK
        )
        var selection_d = _to_device[.int32](ctx, selection)
        var scores_d = _to_device[.float32](ctx, scores)
        ctx.synchronize()

        glm53_kpool_ring_close(
            ctx,
            ring_pooled_d.unsafe_ptr().as_unsafe_any_origin(),
            closed_d.unsafe_ptr().as_unsafe_any_origin(),
            tail_d.unsafe_ptr().as_unsafe_any_origin(),
            k_d.unsafe_ptr().as_unsafe_any_origin(),
            gate_d.unsafe_ptr().as_unsafe_any_origin(),
            ape_d.unsafe_ptr().as_unsafe_any_origin(),
            iro_d.unsafe_ptr().as_unsafe_any_origin(),
            cl_d.unsafe_ptr().as_unsafe_any_origin(),
            slots_d.unsafe_ptr().as_unsafe_any_origin(),
            batch,
        )
        glm53_store_pooled(
            ctx,
            ring_pooled_d.unsafe_ptr().as_unsafe_any_origin(),
            ring_off_d.unsafe_ptr().as_unsafe_any_origin(),
            closed_d.unsafe_ptr().as_unsafe_any_origin(),
            codes_d.unsafe_ptr().as_unsafe_any_origin(),
            scales_d.unsafe_ptr().as_unsafe_any_origin(),
            lut_d.unsafe_ptr().as_unsafe_any_origin(),
            batch,
            max_pages,
            layers,
            layer,
        )
        glm53_kpool_compress(
            ctx,
            compressed_d.unsafe_ptr().as_unsafe_any_origin(),
            k_d.unsafe_ptr().as_unsafe_any_origin(),
            gate_d.unsafe_ptr().as_unsafe_any_origin(),
            ape_d.unsafe_ptr().as_unsafe_any_origin(),
            iro_d.unsafe_ptr().as_unsafe_any_origin(),
            pro_d.unsafe_ptr().as_unsafe_any_origin(),
            cl_d.unsafe_ptr().as_unsafe_any_origin(),
            batch,
        )
        glm53_kpool_seed_tail(
            ctx,
            tail_d.unsafe_ptr().as_unsafe_any_origin(),
            k_d.unsafe_ptr().as_unsafe_any_origin(),
            gate_d.unsafe_ptr().as_unsafe_any_origin(),
            iro_d.unsafe_ptr().as_unsafe_any_origin(),
            cl_d.unsafe_ptr().as_unsafe_any_origin(),
            slots_d.unsafe_ptr().as_unsafe_any_origin(),
            batch,
        )
        glm53_store_pooled(
            ctx,
            compressed_d.unsafe_ptr().as_unsafe_any_origin(),
            pro_d.unsafe_ptr().as_unsafe_any_origin(),
            first_d.unsafe_ptr().as_unsafe_any_origin(),
            codes_d.unsafe_ptr().as_unsafe_any_origin(),
            scales_d.unsafe_ptr().as_unsafe_any_origin(),
            lut_d.unsafe_ptr().as_unsafe_any_origin(),
            batch,
            max_pages,
            layers,
            layer,
        )
        glm53_index_score_topk(
            ctx,
            pool_ids_d.unsafe_ptr().as_unsafe_any_origin(),
            q_d.unsafe_ptr().as_unsafe_any_origin(),
            qs_d.unsafe_ptr().as_unsafe_any_origin(),
            codes_d.unsafe_ptr().as_unsafe_any_origin(),
            scales_d.unsafe_ptr().as_unsafe_any_origin(),
            lut_d.unsafe_ptr().as_unsafe_any_origin(),
            iro_d.unsafe_ptr().as_unsafe_any_origin(),
            cl_d.unsafe_ptr().as_unsafe_any_origin(),
            batch,
            total,
            max_q,
            max_cache,
            max_pages,
            layers,
            layer,
            Optional[F32Ptr](scores_d.unsafe_ptr().as_unsafe_any_origin()),
        )
        glm53_kpool_expand_topk(
            ctx,
            selection_d.unsafe_ptr().as_unsafe_any_origin(),
            pool_ids_d.unsafe_ptr().as_unsafe_any_origin(),
            iro_d.unsafe_ptr().as_unsafe_any_origin(),
            cl_d.unsafe_ptr().as_unsafe_any_origin(),
            batch,
            total,
        )
        ctx.synchronize()

        _to_host(ctx, ring_pooled_d, ring_pooled)
        _to_host(ctx, closed_d, closed)
        _to_host(ctx, compressed_d, compressed)
        _to_host(ctx, selection_d, selection)
        _to_host(ctx, scores_d, scores)
        c.check_pools(s, ring_pooled, closed.reshape(-1), compressed)
        c.keep_scores(s, scores, mnp, selection)
        var check_mla = False
        for m in layer_case.MLA_STEPS:
            if Int(py=m) == s:
                check_mla = True
        if check_mla:
            var mi = layer_case.mla_inputs(s)
            var q_mla = mi["q"]
            var q_mla_d = _to_device[.float16](ctx, q_mla)
            var out_d = ctx.enqueue_create_buffer[.float16](Int(py=q_mla.size))
            mla_sparse_attention[8](
                ctx,
                q_mla_d.unsafe_ptr().as_unsafe_any_origin(),
                mla_pool_d.unsafe_ptr().as_unsafe_any_origin(),
                out_d.unsafe_ptr().as_unsafe_any_origin(),
                iro_d.unsafe_ptr().as_unsafe_any_origin(),
                cl_d.unsafe_ptr().as_unsafe_any_origin(),
                lut_d.unsafe_ptr().as_unsafe_any_origin(),
                selection_d.unsafe_ptr().as_unsafe_any_origin(),
                max_pages,
                Int(py=mla.MLA_LAYERS),
                UInt32(Int(py=mla.MLA_LAYER)),
                batch,
                total,
                Float16(Float64(py=mla.MLA_SCALE)),
            )
            ctx.synchronize()
            var out = mla.empty(q_mla.shape, "float16")
            _to_host(ctx, out_d, out)
            _ = layer_case.check(s, out, selection)
        c.finish_step(s)

    _to_host(ctx, codes_d, codes)
    _to_host(ctx, scales_d, scales)
    c.check_cache(codes, scales)
    return c.ok.__bool__() and layer_case.ok.__bool__()


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_indexer_golden")
    var ok: Bool
    with DeviceContext.qaic() as ctx:
        ok = _run_layer(ctx, golden)
    print("glm53 sparse layer:", "PASS" if ok else "FAIL")
    if not ok:
        exit(1)
