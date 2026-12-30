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
# `dsa_decode_core` (`attention.glm53.dsa.decode_core`), the fused DSA decode step, on
# one SoC at the TP8 shape (8 MLA heads), chained over the cases of
# `glm53_dsa_golden.py`: decode batches 1, 8 and 20, contexts from 30 to 8192
# tokens, sequences short and long of the 512-pool line, scattered tail-ring
# rows and pages. Prefill chunks build the caches through the separate ops on
# two copies; each decode step then runs the separate ops on copy A and the
# fused op on copy B, and `glm53_dsa_golden.py` checks B against A bit for bit
# and against the goldens. First it checks that `dsa_scratch`, the registered
# op's device scratch, is one buffer across calls.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_dsa_decode_core.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.dsa_decode_core import (
    dsa_decode_core,
    dsa_scratch,
    dsa_merge_scratch_words,
)
from builtin_kernels.qaic.glm53.indexer import (
    GLM53_INDEX_POOL_TOPK,
    GLM53_INDEX_SELECTION_WIDTH,
    glm53_index_score_topk,
    glm53_kpool_compress,
    glm53_kpool_expand_topk,
    glm53_kpool_ring_close,
    glm53_kpool_seed_tail,
    glm53_store_pooled,
)
from builtin_kernels.qaic.glm53.mla import mla_store_latent

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _HEADS = 8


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


struct IndexState:
    """One copy of the index cache and the tail ring."""

    var codes: DeviceBuffer[.int8]
    var scales: DeviceBuffer[.float16]
    var tail: DeviceBuffer[.float16]

    def __init__(out self, ctx: DeviceContext, bufs: PythonObject) raises:
        self.codes = _to_device[.int8](ctx, bufs[0])
        self.scales = _to_device[.float16](ctx, bufs[1])
        self.tail = _to_device[.float16](ctx, bufs[2])


def _indexer_step(
    ctx: DeviceContext,
    golden: PythonObject,
    c: PythonObject,
    st: PythonObject,
    mut state: IndexState,
    mut lut: DeviceBuffer[.uint32],
    mut slots: DeviceBuffer[.uint32],
    mut ape: DeviceBuffer[.float32],
    mut selection: DeviceBuffer[.int32],
) raises:
    """One step of the separate indexer ops, as `layers/mla.py` chains them,
    on `state`; the selection goes to `selection`."""
    var batch = Int(py=c.batch)
    var layers = Int(py=golden.LAYERS)
    var layer = Int(py=golden.LAYER)
    var max_pages = Int(py=c.lut.shape[1])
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
    var ring_pooled_d = ctx.enqueue_create_buffer[.float16](batch * 128)
    var closed_d = ctx.enqueue_create_buffer[.int32](batch)
    var compressed_d = ctx.enqueue_create_buffer[.float16](
        max(num_pools, 1) * 128
    )
    var pool_ids_d = ctx.enqueue_create_buffer[.int32](
        total * GLM53_INDEX_POOL_TOPK
    )
    ctx.synchronize()
    glm53_kpool_ring_close(
        ctx,
        ring_pooled_d.unsafe_ptr().as_unsafe_any_origin(),
        closed_d.unsafe_ptr().as_unsafe_any_origin(),
        state.tail.unsafe_ptr().as_unsafe_any_origin(),
        k_d.unsafe_ptr().as_unsafe_any_origin(),
        gate_d.unsafe_ptr().as_unsafe_any_origin(),
        ape.unsafe_ptr().as_unsafe_any_origin(),
        iro_d.unsafe_ptr().as_unsafe_any_origin(),
        cl_d.unsafe_ptr().as_unsafe_any_origin(),
        slots.unsafe_ptr().as_unsafe_any_origin(),
        batch,
    )
    glm53_store_pooled(
        ctx,
        ring_pooled_d.unsafe_ptr().as_unsafe_any_origin(),
        ring_off_d.unsafe_ptr().as_unsafe_any_origin(),
        closed_d.unsafe_ptr().as_unsafe_any_origin(),
        state.codes.unsafe_ptr().as_unsafe_any_origin(),
        state.scales.unsafe_ptr().as_unsafe_any_origin(),
        lut.unsafe_ptr().as_unsafe_any_origin(),
        batch,
        max_pages,
        layers,
        layer,
    )
    if num_pools > 0:
        glm53_kpool_compress(
            ctx,
            compressed_d.unsafe_ptr().as_unsafe_any_origin(),
            k_d.unsafe_ptr().as_unsafe_any_origin(),
            gate_d.unsafe_ptr().as_unsafe_any_origin(),
            ape.unsafe_ptr().as_unsafe_any_origin(),
            iro_d.unsafe_ptr().as_unsafe_any_origin(),
            pro_d.unsafe_ptr().as_unsafe_any_origin(),
            cl_d.unsafe_ptr().as_unsafe_any_origin(),
            batch,
        )
    glm53_kpool_seed_tail(
        ctx,
        state.tail.unsafe_ptr().as_unsafe_any_origin(),
        k_d.unsafe_ptr().as_unsafe_any_origin(),
        gate_d.unsafe_ptr().as_unsafe_any_origin(),
        iro_d.unsafe_ptr().as_unsafe_any_origin(),
        cl_d.unsafe_ptr().as_unsafe_any_origin(),
        slots.unsafe_ptr().as_unsafe_any_origin(),
        batch,
    )
    if num_pools > 0:
        glm53_store_pooled(
            ctx,
            compressed_d.unsafe_ptr().as_unsafe_any_origin(),
            pro_d.unsafe_ptr().as_unsafe_any_origin(),
            first_d.unsafe_ptr().as_unsafe_any_origin(),
            state.codes.unsafe_ptr().as_unsafe_any_origin(),
            state.scales.unsafe_ptr().as_unsafe_any_origin(),
            lut.unsafe_ptr().as_unsafe_any_origin(),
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
        state.codes.unsafe_ptr().as_unsafe_any_origin(),
        state.scales.unsafe_ptr().as_unsafe_any_origin(),
        lut.unsafe_ptr().as_unsafe_any_origin(),
        iro_d.unsafe_ptr().as_unsafe_any_origin(),
        cl_d.unsafe_ptr().as_unsafe_any_origin(),
        batch,
        total,
        Int(py=st["max_seqlen_q"]),
        Int(py=st["max_cache_length"]),
        max_pages,
        layers,
        layer,
    )
    glm53_kpool_expand_topk(
        ctx,
        selection.unsafe_ptr().as_unsafe_any_origin(),
        pool_ids_d.unsafe_ptr().as_unsafe_any_origin(),
        iro_d.unsafe_ptr().as_unsafe_any_origin(),
        cl_d.unsafe_ptr().as_unsafe_any_origin(),
        batch,
        total,
    )
    ctx.synchronize()


def _run_case(
    ctx: DeviceContext,
    golden: PythonObject,
    ix_golden: PythonObject,
    mla_golden: PythonObject,
    name: String,
) raises -> Bool:
    print("case", name)
    var case_data = golden.dsa_case(name)
    var c = case_data.ix
    var batch = Int(py=c.batch)
    var layers = Int(py=ix_golden.LAYERS)
    var layer = Int(py=ix_golden.LAYER)
    var max_pages = Int(py=c.lut.shape[1])
    var mla_max_pages = Int(py=case_data.mla_lut.shape[1])
    var mla_layers = Int(py=mla_golden.MLA_LAYERS)
    var bufs = ix_golden.cache_buffers(c)
    var state_a = IndexState(ctx, bufs)
    var state_b = IndexState(ctx, bufs)
    var lut_d = _to_device[.uint32](ctx, c.lut)
    var slots_d = _to_device[.uint32](ctx, c.slots)
    var ape_d = _to_device[.float32](ctx, c.ape)
    var mla_lut_d = _to_device[.uint32](ctx, case_data.mla_lut)
    var pool_a = _to_device[.float16](ctx, case_data.pool)
    var pool_b = _to_device[.float16](ctx, case_data.pool)
    var gamma_d = _to_device[.float16](ctx, case_data.gamma)
    var merge_d = ctx.enqueue_create_buffer[.int32](
        dsa_merge_scratch_words(batch)
    )
    ctx.synchronize()

    for s in range(Int(py=c.nsteps)):
        var st = c.step(s)
        var total = Int(py=st["total"])
        var selection = golden_buf(ix_golden, total)
        var selection_a = _to_device[.int32](ctx, selection)
        var selection_b = _to_device[.int32](ctx, selection)
        _indexer_step(
            ctx, ix_golden, c, st, state_a, lut_d, slots_d, ape_d, selection_a
        )
        if not Bool(py=case_data.is_decode(s)):
            _indexer_step(
                ctx,
                ix_golden,
                c,
                st,
                state_b,
                lut_d,
                slots_d,
                ape_d,
                selection_b,
            )
            c.finish_step(s)
            continue

        var iro_d = _to_device[.uint32](ctx, st["row_offsets"])
        var cl_d = _to_device[.uint32](ctx, st["cache_lengths"])
        var latent_d = _to_device[.float16](ctx, case_data.latent[s])
        var q_latent = case_data.q_latent[s]
        var q_latent_d = _to_device[.float16](ctx, q_latent)
        var index_q_d = _to_device[.float16](ctx, st["q"])
        var logits_d = _to_device[.float32](ctx, st["qs"])
        var k_d = _to_device[.float16](ctx, st["k"])
        var gate_d = _to_device[.float16](ctx, st["gate"])
        var out_d = ctx.enqueue_create_buffer[.float16](Int(py=q_latent.size))
        ctx.synchronize()
        mla_store_latent(
            latent_d.unsafe_ptr().as_unsafe_any_origin(),
            gamma_d.unsafe_ptr().as_unsafe_any_origin(),
            pool_a.unsafe_ptr().as_unsafe_any_origin(),
            iro_d.unsafe_ptr().as_unsafe_any_origin(),
            cl_d.unsafe_ptr().as_unsafe_any_origin(),
            mla_lut_d.unsafe_ptr().as_unsafe_any_origin(),
            mla_max_pages,
            mla_layers,
            layer,
            batch,
            batch,
            512,
            Float32(Float64(py=mla_golden.MLA_EPS)),
            ctx,
        )
        # `head_logits` is the golden's `qs` itself: both factors are 1.
        dsa_decode_core[_HEADS](
            ctx,
            latent_d.unsafe_ptr().as_unsafe_any_origin(),
            gamma_d.unsafe_ptr().as_unsafe_any_origin(),
            pool_b.unsafe_ptr().as_unsafe_any_origin(),
            mla_lut_d.unsafe_ptr().as_unsafe_any_origin(),
            mla_max_pages,
            mla_layers,
            q_latent_d.unsafe_ptr().as_unsafe_any_origin(),
            out_d.unsafe_ptr().as_unsafe_any_origin(),
            index_q_d.unsafe_ptr().as_unsafe_any_origin(),
            logits_d.unsafe_ptr().as_unsafe_any_origin(),
            k_d.unsafe_ptr().as_unsafe_any_origin(),
            gate_d.unsafe_ptr().as_unsafe_any_origin(),
            ape_d.unsafe_ptr().as_unsafe_any_origin(),
            state_b.tail.unsafe_ptr().as_unsafe_any_origin(),
            slots_d.unsafe_ptr().as_unsafe_any_origin(),
            state_b.codes.unsafe_ptr().as_unsafe_any_origin(),
            state_b.scales.unsafe_ptr().as_unsafe_any_origin(),
            lut_d.unsafe_ptr().as_unsafe_any_origin(),
            max_pages,
            layers,
            iro_d.unsafe_ptr().as_unsafe_any_origin(),
            cl_d.unsafe_ptr().as_unsafe_any_origin(),
            merge_d.unsafe_ptr().as_unsafe_any_origin(),
            selection_b.unsafe_ptr().as_unsafe_any_origin(),
            layer,
            batch,
            1.0,
            1.0,
            Float32(Float64(py=mla_golden.MLA_EPS)),
            Float16(Float64(py=mla_golden.MLA_SCALE)),
        )
        ctx.synchronize()

        var sel_b = golden_buf(ix_golden, total)
        var sel_a = golden_buf(ix_golden, total)
        _to_host(ctx, selection_b, sel_b)
        _to_host(ctx, selection_a, sel_a)
        var out = mla_golden.empty(q_latent.shape, "float16")
        _to_host(ctx, out_d, out)
        var pool_host_b = case_data.pool.copy()
        var pool_host_a = case_data.pool.copy()
        _to_host(ctx, pool_b, pool_host_b)
        _to_host(ctx, pool_a, pool_host_a)
        var host_b = ix_golden.cache_buffers(c)
        var host_a = ix_golden.cache_buffers(c)
        _to_host(ctx, state_b.codes, host_b[0])
        _to_host(ctx, state_b.scales, host_b[1])
        _to_host(ctx, state_b.tail, host_b[2])
        _to_host(ctx, state_a.codes, host_a[0])
        _to_host(ctx, state_a.scales, host_a[1])
        _to_host(ctx, state_a.tail, host_a[2])
        case_data.check_decode(
            s,
            sel_b,
            out,
            pool_host_b,
            host_b[0],
            host_b[1],
            host_b[2],
            sel_a,
            pool_host_a,
            host_a[0],
            host_a[1],
            host_a[2],
        )
        c.finish_step(s)

    var final_b = ix_golden.cache_buffers(c)
    _to_host(ctx, state_b.codes, final_b[0])
    _to_host(ctx, state_b.scales, final_b[1])
    return Bool(py=case_data.finish(final_b[0], final_b[1]))


def _scratch_is_stable(ctx: DeviceContext) raises -> Bool:
    """The registered op's scratch is one buffer per device: the same on
    every call, replaced only to grow. The runtime keeps every buffer it
    frees for reuse at that size, so intermediates allocated per step stay
    resident for each new size; in the model the DSA layers' prefill
    intermediates helped exhaust the SoC's DDR."""
    var words = dsa_merge_scratch_words(1) + GLM53_INDEX_SELECTION_WIDTH
    var first = Int(dsa_scratch(ctx, words))
    var again = Int(dsa_scratch(ctx, words))
    var grown = Int(dsa_scratch(ctx, 8 * words))
    var after = Int(dsa_scratch(ctx, words))
    var stable = first == again and grown == after
    print(
        "scratch: same buffer on repeat",
        first == again,
        ", kept after growing",
        grown == after,
        "->",
        "PASS" if stable else "FAIL",
    )
    return stable


def golden_buf(ix_golden: PythonObject, rows: Int) raises -> PythonObject:
    return ix_golden.buf(rows, GLM53_INDEX_SELECTION_WIDTH, "int32")


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_dsa_golden")
    var ix_golden = Python.import_module("glm53_indexer_golden")
    var mla_golden = Python.import_module("glm53_golden")
    var ok = True
    with DeviceContext.qaic() as ctx:
        ok = ok and _scratch_is_stable(ctx)
        for name in golden.dsa_case_names():
            var passed = _run_case(
                ctx, golden, ix_golden, mla_golden, String(py=name)
            )
            print("case", String(py=name), "PASS" if passed else "FAIL")
            ok = ok and passed
    print("glm53 dsa decode core:", "PASS" if ok else "FAIL")
    if not ok:
        exit(1)
