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
# GLM-5.3-Flash k-pooled DSA indexer (option D: int8 pooled keys, fp16 query)
# on one SoC, step by step as the graph runs it: ring close, store, compress,
# seed, store, score and top-512, expand. Every step's pooled keys, scores and
# selection, and the final index cache, are checked in
# `glm53_indexer_golden.py` against `pool_channel` + MXINT8, the exact scores
# of the stored codes, and the float reference (the torch reference's
# algorithm in float64).
#
# Cases: prefill (2048-token chunks) to contexts 2048, 4096 and 8192; decode
# steps that end at 2048, 4096 and 8192 across a pool boundary (the tail
# ring); a ragged batch of three with an empty step; and the 8192 decode case
# again with the select's chunk-and-merge path forced (MAXC 1024).
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_indexer.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.indexer import (
    F32Ptr,
    GLM53_INDEX_POOL_TOPK,
    GLM53_INDEX_SELECTION_WIDTH,
    GLM53_INDEX_SEL_MAXC,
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


def _run_case[
    MAXC: Int
](ctx: DeviceContext, golden: PythonObject, name: String) raises -> Bool:
    var c = golden.case(name)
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
        glm53_index_score_topk[MAXC](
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
        c.finish_step(s)

    _to_host(ctx, codes_d, codes)
    _to_host(ctx, scales_d, scales)
    c.check_cache(codes, scales)
    return c.ok.__bool__()


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_indexer_golden")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var cases: List[String] = [
            "prefill_ctx2048",
            "prefill_ctx4096",
            "prefill_ctx8192",
            "decode_ctx2048",
            "decode_ctx4096",
            "decode_ctx8192",
            "ragged",
        ]
        for name in cases:
            if not _run_case[GLM53_INDEX_SEL_MAXC](ctx, golden, name):
                all_ok = False
        print("merge path (MAXC 1024):")
        if not _run_case[1024](ctx, golden, "decode_ctx8192"):
            all_ok = False
    print("glm53 indexer:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
