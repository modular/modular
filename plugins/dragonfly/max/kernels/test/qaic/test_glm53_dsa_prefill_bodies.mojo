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
# GLM-5.3-Flash DSA prefill bodies (`dsa_prefill.mojo`) on one SoC, the
# multi-token stages a layer kernel calls between the projections and `o_proj`:
#
# * `dsa_pool_store_body` and `dsa_select_expand_body` run the indexer's steps
#   against the separate ops' chain (ring close, store, compress, seed, store,
#   score and top-k, expand) on the same inputs: the index cache, the tail ring
#   and the selection must be bit-identical, and the new chain's cache and
#   selections are graded against `glm53_indexer_golden.py` as the indexer test
#   grades the old one. A step whose rows all rank at most 512 pools runs no
#   scorer in the new chain. Cases: 128 and 1024 tokens, a ragged batch of four
#   whose second step meets every ring state, two-chunk prefills to contexts
#   4096 and 8192 (scores, top-512 over more than 512 pools, and the chunk
#   merge at MAXC 1024); the ragged case also stores with the fp16 `ape`.
# * `index_head_logits_body`: `qs` against a float64 golden and against the
#   fp16-to-fp32 casts, the router matmul and the `qs` kernel (fp32 rounding).
# * `index_k_norm_body`: the indexer's `k_norm` against a float64 layer norm.
# * `head_transpose_body`: both directions, exact.
# * `mla_sparse_body` in one module with the standalone sparse MLA op: the
#   attention outputs must match bit for bit and the module must compile with
#   both (the offload module splitter keeps kernels that wrap one attention
#   specialization together and only one kernel id survives). At one core per
#   row the body packs the rows that select every position into shared passes,
#   as the layer kernel does; the case after a 2040-token cache mixes them
#   with rows that select 512 pools in score order.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_dsa_prefill_bodies.mojo.test

from std.bit import log2_floor
from std.math import ceildiv
from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer, DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.attention.mha_ragged_paged import (
    fa_ragged_paged_thread_mask,
    sparse_decode_cores_per_unit,
)
from builtin_kernels.qaic.glm53.dsa_decode_core import _index_weights_kernel
from builtin_kernels.qaic.glm53.dsa_prefill import (
    glm53_dsa_pool_store,
    glm53_dsa_select_expand,
    glm53_head_transpose,
    glm53_index_head_logits,
    glm53_index_k_norm,
)
from builtin_kernels.qaic.glm53.indexer import (
    F32Ptr,
    GLM53_INDEX_POOL_TOPK,
    GLM53_INDEX_SELECTION_WIDTH,
    GLM53_INDEX_SEL_MAXC,
    glm53_index_mnp,
    glm53_index_scores,
    glm53_index_score_topk,
    glm53_kpool_compress,
    glm53_kpool_expand_topk,
    glm53_kpool_ring_close,
    glm53_kpool_seed_tail,
    glm53_store_pooled,
)
from builtin_kernels.qaic.glm53.mla import (
    GLM53_MLA_LATENT_DIM,
    GLM53_MLA_MAX_PROMPT,
    GLM53_MLA_PAGE,
    GLM53_MLA_SELECTION_WIDTH,
    mla_sparse_attention,
    mla_sparse_body,
)
from builtin_kernels.qaic.glm53.router_matmul import router_matmul_f32
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _TOPK = GLM53_INDEX_POOL_TOPK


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


def _run_indexer_case[
    MAXC: Int, ape16: Bool
](
    ctx: DeviceContext,
    golden: PythonObject,
    helpers: PythonObject,
    name: String,
) raises -> Bool:
    var c = golden.case(name)
    var batch = Int(py=c.batch)
    var layers = Int(py=golden.LAYERS)
    var layer = Int(py=golden.LAYER)
    var old = golden.cache_buffers(c)
    var new = golden.cache_buffers(c)
    var codes_o = _to_device[.int8](ctx, old[0])
    var scales_o = _to_device[.float16](ctx, old[1])
    var tail_o = _to_device[.float16](ctx, old[2])
    var codes_n = _to_device[.int8](ctx, new[0])
    var scales_n = _to_device[.float16](ctx, new[1])
    var tail_n = _to_device[.float16](ctx, new[2])
    var lut_d = _to_device[.uint32](ctx, c.lut)
    var slots_d = _to_device[.uint32](ctx, c.slots)
    var ape_d = _to_device[.float32](ctx, c.ape)
    var ape16_d = _to_device[.float16](ctx, helpers.to_f16(c.ape))
    var max_pages = Int(py=c.lut.shape[1])
    var all_ok = True
    var scored_steps = 0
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
        var max_pools = (max_cache + max_q) // 4
        var mnp = glm53_index_mnp(max_pools)
        var ring_pooled_d = _to_device[.float16](
            ctx, golden.buf(batch, 128, "float16")
        )
        var closed_d = _to_device[.int32](ctx, golden.buf(batch, 1, "int32"))
        var compressed_d = _to_device[.float16](
            ctx, golden.buf(num_pools, 128, "float16")
        )
        var pool_ids_d = ctx.enqueue_create_buffer[.int32](
            max(total, 1) * _TOPK
        )
        var selection_o = golden.buf(
            total, GLM53_INDEX_SELECTION_WIDTH, "int32"
        )
        var selection_n = golden.buf(
            total, GLM53_INDEX_SELECTION_WIDTH, "int32"
        )
        var selection_o_d = _to_device[.int32](ctx, selection_o)
        var selection_n_d = _to_device[.int32](ctx, selection_n)
        var scores_o_d = _to_device[.float32](
            ctx, golden.buf(total, mnp, "float32")
        )
        var scores_n_d = _to_device[.float32](
            ctx, golden.buf(total, mnp, "float32")
        )
        ctx.synchronize()

        # The separate ops' chain.
        glm53_kpool_ring_close(
            ctx,
            ring_pooled_d.unsafe_ptr().as_unsafe_any_origin(),
            closed_d.unsafe_ptr().as_unsafe_any_origin(),
            tail_o.unsafe_ptr().as_unsafe_any_origin(),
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
            codes_o.unsafe_ptr().as_unsafe_any_origin(),
            scales_o.unsafe_ptr().as_unsafe_any_origin(),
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
            tail_o.unsafe_ptr().as_unsafe_any_origin(),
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
            codes_o.unsafe_ptr().as_unsafe_any_origin(),
            scales_o.unsafe_ptr().as_unsafe_any_origin(),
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
            codes_o.unsafe_ptr().as_unsafe_any_origin(),
            scales_o.unsafe_ptr().as_unsafe_any_origin(),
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
            Optional[F32Ptr](scores_o_d.unsafe_ptr().as_unsafe_any_origin()),
        )
        glm53_kpool_expand_topk(
            ctx,
            selection_o_d.unsafe_ptr().as_unsafe_any_origin(),
            pool_ids_d.unsafe_ptr().as_unsafe_any_origin(),
            iro_d.unsafe_ptr().as_unsafe_any_origin(),
            cl_d.unsafe_ptr().as_unsafe_any_origin(),
            batch,
            total,
        )

        # The bodies.
        comptime if ape16:
            glm53_dsa_pool_store[DType.float16](
                ctx,
                k_d.unsafe_ptr().as_unsafe_any_origin(),
                gate_d.unsafe_ptr().as_unsafe_any_origin(),
                ape16_d.unsafe_ptr().as_unsafe_any_origin(),
                tail_n.unsafe_ptr().as_unsafe_any_origin(),
                slots_d.unsafe_ptr().as_unsafe_any_origin(),
                cl_d.unsafe_ptr().as_unsafe_any_origin(),
                iro_d.unsafe_ptr().as_unsafe_any_origin(),
                pro_d.unsafe_ptr().as_unsafe_any_origin(),
                first_d.unsafe_ptr().as_unsafe_any_origin(),
                codes_n.unsafe_ptr().as_unsafe_any_origin(),
                scales_n.unsafe_ptr().as_unsafe_any_origin(),
                lut_d.unsafe_ptr().as_unsafe_any_origin(),
                batch,
                max_pages,
                layers,
                layer,
            )
        else:
            glm53_dsa_pool_store[DType.float32](
                ctx,
                k_d.unsafe_ptr().as_unsafe_any_origin(),
                gate_d.unsafe_ptr().as_unsafe_any_origin(),
                ape_d.unsafe_ptr().as_unsafe_any_origin(),
                tail_n.unsafe_ptr().as_unsafe_any_origin(),
                slots_d.unsafe_ptr().as_unsafe_any_origin(),
                cl_d.unsafe_ptr().as_unsafe_any_origin(),
                iro_d.unsafe_ptr().as_unsafe_any_origin(),
                pro_d.unsafe_ptr().as_unsafe_any_origin(),
                first_d.unsafe_ptr().as_unsafe_any_origin(),
                codes_n.unsafe_ptr().as_unsafe_any_origin(),
                scales_n.unsafe_ptr().as_unsafe_any_origin(),
                lut_d.unsafe_ptr().as_unsafe_any_origin(),
                batch,
                max_pages,
                layers,
                layer,
            )
        var scored = max_pools > _TOPK
        if scored:
            scored_steps += 1
            if max_q >= 16:
                glm53_index_scores[512](
                    ctx,
                    scores_n_d.unsafe_ptr().as_unsafe_any_origin(),
                    mnp,
                    q_d.unsafe_ptr().as_unsafe_any_origin(),
                    qs_d.unsafe_ptr().as_unsafe_any_origin(),
                    codes_n.unsafe_ptr().as_unsafe_any_origin(),
                    scales_n.unsafe_ptr().as_unsafe_any_origin(),
                    lut_d.unsafe_ptr().as_unsafe_any_origin(),
                    iro_d.unsafe_ptr().as_unsafe_any_origin(),
                    cl_d.unsafe_ptr().as_unsafe_any_origin(),
                    batch,
                    max_q,
                    max_pages,
                    layers,
                    layer,
                    max_pools,
                )
            else:
                glm53_index_scores[32](
                    ctx,
                    scores_n_d.unsafe_ptr().as_unsafe_any_origin(),
                    mnp,
                    q_d.unsafe_ptr().as_unsafe_any_origin(),
                    qs_d.unsafe_ptr().as_unsafe_any_origin(),
                    codes_n.unsafe_ptr().as_unsafe_any_origin(),
                    scales_n.unsafe_ptr().as_unsafe_any_origin(),
                    lut_d.unsafe_ptr().as_unsafe_any_origin(),
                    iro_d.unsafe_ptr().as_unsafe_any_origin(),
                    cl_d.unsafe_ptr().as_unsafe_any_origin(),
                    batch,
                    max_q,
                    max_pages,
                    layers,
                    layer,
                    max_pools,
                )
        glm53_dsa_select_expand[MAXC](
            ctx,
            scores_n_d.unsafe_ptr().as_unsafe_any_origin(),
            selection_n_d.unsafe_ptr().as_unsafe_any_origin(),
            iro_d.unsafe_ptr().as_unsafe_any_origin(),
            cl_d.unsafe_ptr().as_unsafe_any_origin(),
            batch,
            total,
            mnp,
            max_pools,
        )
        ctx.synchronize()

        _to_host(ctx, selection_o_d, selection_o)
        _to_host(ctx, selection_n_d, selection_n)
        _to_host(ctx, codes_o, old[0])
        _to_host(ctx, scales_o, old[1])
        _to_host(ctx, tail_o, old[2])
        _to_host(ctx, codes_n, new[0])
        _to_host(ctx, scales_n, new[1])
        _to_host(ctx, tail_n, new[2])
        var same_sel = Bool(py=helpers.same(selection_o, selection_n))
        var same_codes = Bool(py=helpers.same(old[0], new[0]))
        var same_scales = Bool(py=helpers.same(old[1], new[1]))
        var same_tail = Bool(py=helpers.same(old[2], new[2]))
        var step_ok = same_sel and same_codes and same_scales and same_tail
        print(
            name,
            "step",
            s,
            "rows",
            total,
            "scorer",
            "run" if scored else "skipped",
            ": selection",
            same_sel,
            "codes",
            same_codes,
            "scales",
            same_scales,
            "tail",
            same_tail,
            "bit-identical to the separate ops ->",
            "PASS" if step_ok else "FAIL",
        )
        all_ok = all_ok and step_ok
        if scored:
            var scores = golden.buf(total, mnp, "float32")
            _to_host(ctx, scores_n_d, scores)
            c.keep_scores(s, scores, mnp, selection_n)
        else:
            c.keep_scores(s, Python.none(), mnp, selection_n)
        c.finish_step(s)

    c.check_cache(new[0], new[1])
    return all_ok and c.ok.__bool__()


def _run_qs(
    ctx: DeviceContext, helpers: PythonObject, tokens: Int, seed: Int
) raises -> Bool:
    var cs = helpers.qs_case(tokens, seed)
    var heads = Int(py=helpers.HEADS)
    var hidden = Int(py=helpers.HIDDEN)
    var x_d = _to_device[.float16](ctx, cs.x)
    var w_d = _to_device[.float16](ctx, cs.w)
    var x32_d = _to_device[.float32](ctx, cs.x32)
    var w32_d = _to_device[.float32](ctx, cs.w32)
    var logits_d = ctx.enqueue_create_buffer[.float32](tokens * heads)
    var old_d = ctx.enqueue_create_buffer[.float32](tokens * heads)
    var new_d = ctx.enqueue_create_buffer[.float32](tokens * heads)
    ctx.synchronize()
    var head_scale = Float32(Float64(py=cs.head_scale))
    var dim_scale = Float32(Float64(py=cs.dim_scale))
    router_matmul_f32[](
        x32_d.unsafe_ptr().as_unsafe_any_origin(),
        w32_d.unsafe_ptr().as_unsafe_any_origin(),
        logits_d.unsafe_ptr().as_unsafe_any_origin(),
        tokens,
        hidden,
        heads,
        ctx,
    )
    var weights = ctx.compile_function[_index_weights_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
        weights,
        old_d.unsafe_ptr().as_unsafe_any_origin(),
        logits_d.unsafe_ptr().as_unsafe_any_origin(),
        tokens,
        head_scale,
        dim_scale,
        DRAGONFLY_NUM_CORES,
    )
    glm53_index_head_logits(
        ctx,
        new_d.unsafe_ptr().as_unsafe_any_origin(),
        x_d.unsafe_ptr().as_unsafe_any_origin(),
        w_d.unsafe_ptr().as_unsafe_any_origin(),
        tokens,
        hidden,
        heads,
        head_scale,
        dim_scale,
    )
    ctx.synchronize()
    var got = helpers.zeros([tokens, heads], "float32")
    var old = helpers.zeros([tokens, heads], "float32")
    _to_host(ctx, new_d, got)
    _to_host(ctx, old_d, old)
    var result = cs.check(got, old)
    print(String(result[1]))
    return Bool(py=result[0])


def _run_k_norm(
    ctx: DeviceContext, helpers: PythonObject, tokens: Int, seed: Int
) raises -> Bool:
    var cs = helpers.k_norm_case(tokens, seed)
    var x_d = _to_device[.float16](ctx, cs.x)
    var gamma_d = _to_device[.float16](ctx, cs.gamma)
    var beta_d = _to_device[.float16](ctx, cs.beta)
    var out_d = ctx.enqueue_create_buffer[.float16](tokens * 128)
    ctx.synchronize()
    glm53_index_k_norm(
        ctx,
        out_d.unsafe_ptr().as_unsafe_any_origin(),
        x_d.unsafe_ptr().as_unsafe_any_origin(),
        gamma_d.unsafe_ptr().as_unsafe_any_origin(),
        beta_d.unsafe_ptr().as_unsafe_any_origin(),
        tokens,
    )
    ctx.synchronize()
    var got = helpers.zeros([tokens, 128], "float16")
    _to_host(ctx, out_d, got)
    var result = cs.check(got)
    print(String(result[1]))
    return Bool(py=result[0])


def _run_transpose(
    ctx: DeviceContext,
    helpers: PythonObject,
    tokens: Int,
    heads: Int,
    dim: Int,
    seed: Int,
) raises -> Bool:
    var cs = helpers.transpose_case(tokens, heads, dim, seed)
    var src_d = _to_device[.float16](ctx, cs.src)
    var major_d = _to_device[.float16](ctx, cs.heads_major)
    var out_d = ctx.enqueue_create_buffer[.float16](tokens * heads * dim)
    var back_d = ctx.enqueue_create_buffer[.float16](tokens * heads * dim)
    ctx.synchronize()
    glm53_head_transpose[True](
        ctx,
        out_d.unsafe_ptr().as_unsafe_any_origin(),
        src_d.unsafe_ptr().as_unsafe_any_origin(),
        tokens,
        heads,
        dim,
    )
    glm53_head_transpose[False](
        ctx,
        back_d.unsafe_ptr().as_unsafe_any_origin(),
        major_d.unsafe_ptr().as_unsafe_any_origin(),
        tokens,
        heads,
        dim,
    )
    ctx.synchronize()
    var got = helpers.zeros([heads, tokens, dim], "float16")
    var back = helpers.zeros([tokens, heads, dim], "float16")
    _to_host(ctx, out_d, got)
    _to_host(ctx, back_d, back)
    var a = cs.check("to heads-major", got, cs.heads_major)
    var b = cs.check("back to token-major", back, cs.src)
    print(String(a[1]))
    print(String(b[1]))
    return Bool(py=a[0]) and Bool(py=b[0])


# A module with the standalone sparse MLA op's kernels (ring 4) and a caller
# of `mla_sparse_body` on a ring of its own (`_CALLER_RING`), as a layer kernel
# is.
comptime _HEADS = 8
comptime _CALLER_RING = 7


def _caller_kernel[
    unit_cores: Int
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch: Int,
    scale: Float16,
    selection: Pointer[Int32, MutUnsafeAnyOrigin],
):
    mla_sparse_body[
        DRAGONFLY_NUM_CORES,
        _HEADS,
        unit_cores,
        _CALLER_RING,
        GLM53_MLA_MAX_PROMPT if unit_cores == 1 else 1,
    ](
        q,
        kv_blocks,
        output,
        row_offsets,
        cache_lengths,
        lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch,
        scale,
        selection,
    )


def _run_sparse_module(
    ctx: DeviceContext, helpers: PythonObject, tokens: Int, cache: Int
) raises -> Bool:
    var d = helpers.sparse_case(tokens, cache)
    var q_d = _to_device[.float16](ctx, d["q"])
    var pool_d = _to_device[.float16](ctx, d["pool"])
    var iro_d = _to_device[.uint32](ctx, d["row_offsets"])
    var cl_d = _to_device[.uint32](ctx, d["cache_lengths"])
    var lut_d = _to_device[.uint32](ctx, d["lut"])
    var sel_d = _to_device[.int32](ctx, d["selection"])
    var count = tokens * _HEADS * GLM53_MLA_LATENT_DIM
    var ref_d = ctx.enqueue_create_buffer[.float16](count)
    var own_d = ctx.enqueue_create_buffer[.float16](count)
    ctx.synchronize()
    var scale = Float16(1.0 / 16.0)
    var max_pages = Int(py=d["lut"].shape[1])
    var layers = Int(py=d["pool"].shape[2])
    mla_sparse_attention[_HEADS](
        ctx,
        q_d.unsafe_ptr().as_unsafe_any_origin(),
        pool_d.unsafe_ptr().as_unsafe_any_origin(),
        ref_d.unsafe_ptr().as_unsafe_any_origin(),
        iro_d.unsafe_ptr().as_unsafe_any_origin(),
        cl_d.unsafe_ptr().as_unsafe_any_origin(),
        lut_d.unsafe_ptr().as_unsafe_any_origin(),
        sel_d.unsafe_ptr().as_unsafe_any_origin(),
        max_pages,
        layers,
        UInt32(0),
        1,
        tokens,
        scale,
    )
    var live_blocks = min(
        ceildiv(GLM53_MLA_SELECTION_WIDTH, GLM53_MLA_PAGE), max_pages
    )
    var unit = sparse_decode_cores_per_unit(
        tokens, 1, live_blocks, DRAGONFLY_NUM_CORES, True
    )
    comptime for e in range(log2_floor(DRAGONFLY_NUM_CORES) + 1):
        comptime g = 1 << e
        if unit == g:
            comptime kernel = _caller_kernel[
                0 if g == DRAGONFLY_NUM_CORES else g
            ]
            var compiled = ctx.compile_function[kernel]()
            ctx.enqueue_function(
                NPUExecutionConfiguration(
                    num_cores=DRAGONFLY_NUM_CORES,
                    core_thread_mask=UInt32(
                        fa_ragged_paged_thread_mask[n_kv_heads=1]()
                    ),
                ),
                compiled,
                q_d.unsafe_ptr().as_unsafe_any_origin(),
                pool_d.unsafe_ptr().as_unsafe_any_origin(),
                own_d.unsafe_ptr().as_unsafe_any_origin(),
                iro_d.unsafe_ptr().as_unsafe_any_origin(),
                cl_d.unsafe_ptr().as_unsafe_any_origin(),
                lut_d.unsafe_ptr().as_unsafe_any_origin(),
                max_pages,
                layers,
                UInt32(0),
                1,
                scale,
                sel_d.unsafe_ptr().as_unsafe_any_origin(),
            )
    ctx.synchronize()
    var ref_h = helpers.zeros([tokens, _HEADS, GLM53_MLA_LATENT_DIM], "float16")
    var own_h = helpers.zeros([tokens, _HEADS, GLM53_MLA_LATENT_DIM], "float16")
    _to_host(ctx, ref_d, ref_h)
    _to_host(ctx, own_d, own_h)
    var result = helpers.check_sparse(tokens, cache, unit, own_h, ref_h)
    print(String(result[1]))
    return Bool(py=result[0])


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_indexer_golden")
    var helpers = Python.import_module("glm53_dsa_prefill_golden")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        for name in ["prefill_128", "prefill_1024", "ragged_prefill"]:
            if not _run_indexer_case[GLM53_INDEX_SEL_MAXC, False](
                ctx, golden, helpers, name
            ):
                all_ok = False
        print("fp16 ape:")
        if not _run_indexer_case[GLM53_INDEX_SEL_MAXC, True](
            ctx, golden, helpers, "ragged_prefill"
        ):
            all_ok = False
        for name in ["prefill_ctx4096", "prefill_ctx8192"]:
            if not _run_indexer_case[GLM53_INDEX_SEL_MAXC, False](
                ctx, golden, helpers, name
            ):
                all_ok = False
        print("merge path (MAXC 1024):")
        if not _run_indexer_case[1024, False](
            ctx, golden, helpers, "prefill_ctx8192"
        ):
            all_ok = False
        for t in [1, 17, 128, 1024, 1031]:
            if not _run_qs(ctx, helpers, t, 700 + t):
                all_ok = False
            if not _run_k_norm(ctx, helpers, t, 800 + t):
                all_ok = False
        for t in [1, 17, 128, 1024, 1031]:
            if not _run_transpose(ctx, helpers, t, 8, 512, 900 + t):
                all_ok = False
            if not _run_transpose(ctx, helpers, t, 8, 256, 950 + t):
                all_ok = False
        for t in [64, 128]:
            if not _run_sparse_module(ctx, helpers, t, 0):
                all_ok = False
        if not _run_sparse_module(ctx, helpers, 64, 2040):
            all_ok = False
    print("glm53 dsa prefill bodies:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
