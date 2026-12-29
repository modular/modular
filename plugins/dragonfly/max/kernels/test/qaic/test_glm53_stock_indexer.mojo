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
# The kernels of the stock GLM-5.3-Flash indexer ops, with E4M3 pooled keys,
# on the cases of `STOCK_CASES` in `glm53_indexer_golden.py`.
# The checks cover each output and every other byte of the cache.
#
# Run:
#   ./bazelw test --config=local-ai100 --local_test_jobs=1 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_stock_indexer.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.dsa_prefill import glm53_kpool_append
from builtin_kernels.qaic.glm53.indexer import (
    F32Ptr,
    GLM53_INDEX_POOL_TOPK,
    GLM53_INDEX_SELECTION_WIDTH,
    GLM53_INDEX_SEL_MAXC,
    glm53_index_mnp,
    glm53_index_score_topk_fp8,
    glm53_kpool_expand_topk,
    glm53_kpool_seed_tail,
)

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](Int(py=array.size))
    # SAFETY: the golden's arrays are C-contiguous with this dtype,
    # and `array` is alive until the `synchronize`, which ends the copy.
    ctx.enqueue_copy(buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]())
    ctx.synchronize()
    return buffer^


def _to_host[
    dtype: DType
](ctx: DeviceContext, buffer: DeviceBuffer[dtype], array: PythonObject) raises:
    # SAFETY: as in `_to_device`.
    ctx.enqueue_copy(array.ctypes.data.unsafe_get_as_pointer[dtype](), buffer)
    ctx.synchronize()


def _append_fp8(
    ctx: DeviceContext,
    golden: PythonObject,
    c: PythonObject,
    k: DeviceBuffer[.float16],
    gate: DeviceBuffer[.float16],
    ape: DeviceBuffer[.float32],
    tail: DeviceBuffer[.float16],
    slots: DeviceBuffer[.uint32],
    cache_lengths: DeviceBuffer[.uint32],
    row_offsets: DeviceBuffer[.uint32],
    mut codes: DeviceBuffer[.uint8],
    mut scales: DeviceBuffer[.float32],
    lut: DeviceBuffer[.uint32],
    scales_lut: DeviceBuffer[.uint32],
) raises:
    # SAFETY: the golden sizes every array for the case,
    # and the caller synchronizes before it drops a buffer.
    glm53_kpool_append(
        ctx,
        k.unsafe_ptr(),
        gate.unsafe_ptr(),
        ape.unsafe_ptr(),
        tail.unsafe_ptr(),
        slots.unsafe_ptr(),
        cache_lengths.unsafe_ptr(),
        row_offsets.unsafe_ptr(),
        codes.unsafe_ptr(),
        scales.unsafe_ptr(),
        lut.unsafe_ptr(),
        scales_lut.unsafe_ptr(),
        Float32(py=golden.SCALE_UB),
        Int(py=c.batch),
        Int(py=c.lut.shape[1]),
        Int(py=c.scales_lut.shape[1]),
        Int(py=golden.LAYERS),
        Int(py=golden.LAYER),
        Int(py=c.num_pages),
        Int(py=c.scales_num_pages),
    )


def _score_topk_fp8(
    ctx: DeviceContext,
    golden: PythonObject,
    c: PythonObject,
    st: PythonObject,
    mut pool_ids: DeviceBuffer[.int32],
    mut q_codes: DeviceBuffer[.uint8],
    mut qs: DeviceBuffer[.float32],
    mut codes: DeviceBuffer[.uint8],
    mut scales: DeviceBuffer[.float32],
    mut lut: DeviceBuffer[.uint32],
    mut scales_lut: DeviceBuffer[.uint32],
    mut row_offsets: DeviceBuffer[.uint32],
    mut cache_lengths: DeviceBuffer[.uint32],
    mut scores: DeviceBuffer[.float32],
) raises:
    glm53_index_score_topk_fp8[GLM53_INDEX_SEL_MAXC](
        ctx,
        pool_ids.unsafe_ptr().as_unsafe_any_origin(),
        q_codes.unsafe_ptr().as_unsafe_any_origin(),
        qs.unsafe_ptr().as_unsafe_any_origin(),
        codes.unsafe_ptr().as_unsafe_any_origin(),
        scales.unsafe_ptr().as_unsafe_any_origin(),
        lut.unsafe_ptr().as_unsafe_any_origin(),
        scales_lut.unsafe_ptr().as_unsafe_any_origin(),
        row_offsets.unsafe_ptr().as_unsafe_any_origin(),
        cache_lengths.unsafe_ptr().as_unsafe_any_origin(),
        Int(py=c.batch),
        Int(py=st["total"]),
        Int(py=st["max_seqlen_q"]),
        Int(py=st["max_cache_length"]),
        Int(py=c.lut.shape[1]),
        Int(py=c.scales_lut.shape[1]),
        Int(py=golden.LAYERS),
        Int(py=golden.LAYER),
        Optional[F32Ptr](scores.unsafe_ptr().as_unsafe_any_origin()),
    )


def _run_stock_case(
    ctx: DeviceContext, golden: PythonObject, name: String
) raises -> Bool:
    var c = golden.stock_case(name)
    var batch = Int(py=c.batch)
    # `PythonObject.copy` would share the array,
    # and the checks compare the device's bytes with the case's own.
    var codes = golden.host_copy(c.codes)
    var scales = golden.host_copy(c.scales)
    var tail = golden.host_copy(c.tail)
    var codes_d = _to_device[.uint8](ctx, codes)
    var scales_d = _to_device[.float32](ctx, scales)
    var tail_d = _to_device[.float16](ctx, tail)
    var lut_d = _to_device[.uint32](ctx, c.lut)
    var scales_lut_d = _to_device[.uint32](ctx, c.scales_lut)
    var slots_d = _to_device[.uint32](ctx, c.slots)
    var ape_d = _to_device[.float32](ctx, c.ape)
    for s in range(Int(py=c.nsteps)):
        var st = c.step(s)
        var total = Int(py=st["total"])
        var k_d = _to_device[.float16](ctx, st["k"])
        var gate_d = _to_device[.float16](ctx, st["gate"])
        var iro_d = _to_device[.uint32](ctx, st["row_offsets"])
        var cl_d = _to_device[.uint32](ctx, st["cache_lengths"])
        _append_fp8(
            ctx,
            golden,
            c,
            k_d,
            gate_d,
            ape_d,
            tail_d,
            slots_d,
            cl_d,
            iro_d,
            codes_d,
            scales_d,
            lut_d,
            scales_lut_d,
        )
        ctx.synchronize()
        _to_host(ctx, codes_d, codes)
        _to_host(ctx, scales_d, scales)
        c.check_append(s, codes, scales)

        # SAFETY: as in `_append_fp8`.
        glm53_kpool_seed_tail(
            ctx,
            tail_d.unsafe_ptr(),
            k_d.unsafe_ptr(),
            gate_d.unsafe_ptr(),
            iro_d.unsafe_ptr(),
            cl_d.unsafe_ptr(),
            slots_d.unsafe_ptr(),
            batch,
        )
        ctx.synchronize()

        _to_host(ctx, tail_d, tail)
        c.check_tail(s, tail)
        if name == "unmapped":
            # The scorer has no bound on the page ids it reads.
            break

        var q_d = _to_device[.uint8](ctx, st["q_codes"])
        var qs_d = _to_device[.float32](ctx, st["qs"])
        var mnp = glm53_index_mnp(
            (Int(py=st["max_cache_length"]) + Int(py=st["max_seqlen_q"])) // 4
        )
        var scores = golden.buf(total, mnp, "float32")
        var pool_ids = golden.buf(total, GLM53_INDEX_POOL_TOPK, "int32")
        var selection = golden.buf(total, GLM53_INDEX_SELECTION_WIDTH, "int32")
        var scores_d = _to_device[.float32](ctx, scores)
        var pool_ids_d = _to_device[.int32](ctx, pool_ids)
        var selection_d = _to_device[.int32](ctx, selection)
        _score_topk_fp8(
            ctx,
            golden,
            c,
            st,
            pool_ids_d,
            q_d,
            qs_d,
            codes_d,
            scales_d,
            lut_d,
            scales_lut_d,
            iro_d,
            cl_d,
            scores_d,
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

        _to_host(ctx, scores_d, scores)
        _to_host(ctx, pool_ids_d, pool_ids)
        _to_host(ctx, selection_d, selection)
        c.check_scores(s, scores, mnp)
        c.check_pool_ids(s, pool_ids)
        c.check_selection(s, selection, pool_ids)
        c.finish_step(s)
    return c.finish().__bool__()


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_indexer_golden")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        for key in golden.STOCK_CASES:
            var name = String(py=key)
            # The stock ops return before a launch when a step has no rows,
            # so those cases are in the graph test only.
            if name == "no_rows" or name == "no_requests":
                continue
            if not _run_stock_case(ctx, golden, name):
                all_ok = False
    print("glm53 stock indexer:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
