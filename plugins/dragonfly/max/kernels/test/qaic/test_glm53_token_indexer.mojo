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
# The token-level DSA indexer (`kpool` 1) on one SoC, step by step: the key
# and query RoPE with the int8 key store, then the scorer and the top-2048
# select. The rotated query, the stored codes and scales, the scores and the
# selection are checked in `glm53_token_indexer_golden.py`, and the top-2048
# overlap with the GPU's FP8 path is reported.
#
# Cases: prefill of 37 and of 2053 tokens (contexts below, at and above
# 2048); decode steps at contexts 2047 to 2049 and 8190 to 8192; a ragged batch of four
# with empty steps and page crossings; a context past 16384; and one long
# sequence decoding at 32767 to 32769 keys (around the one-pass select of
# GLM53_INDEX_TOKEN_SEL_MAXC, past which the select ranks chunks and merges
# their winners), at 131071 to 131073 (where the merge of 16384-key chunks
# ended) and at 200000, then prefilling 20 rows from 200001 keys; and one
# sequence at B200's longest context, decoding at 524287 to 524289 keys (one
# merge of 16 chunks ends at 524288, past it two merge levels) and at 1048575
# and 1048576. In the `unmapped` case some pages of the MLA page table are
# unmapped (entries at or above the cache's block count), whose kept positions
# must be -1, as B200's remap writes them.
# GLM53_TOKEN_INDEXER_SMOKE=1 runs only the smallest case;
# GLM53_TOKEN_INDEXER_CASES (comma-separated case names) runs those.
#
# The select writes each kept token's physical row of the MLA latent cache,
# through a page table shuffled apart from the index-K cache's; the golden
# maps its oracle positions through it. GLM53_TOKEN_INDEXER_IDENTITY_REMAP=1
# passes an identity page table instead (the remap missing), which every case
# must FAIL: the negative control of the physical-row checks.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_token_indexer.mojo.test

from std.os import getenv
from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.indexer import (
    F32Ptr,
    GLM53_INDEX_TOKEN_SEL_MAXC,
    GLM53_INDEX_TOPK,
    glm53_index_mnp,
    glm53_index_rope_store,
    glm53_index_score_topk,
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


def _run_case(
    ctx: DeviceContext, golden: PythonObject, name: String
) raises -> Bool:
    var c = golden.case(name)
    var batch = Int(py=c.batch)
    var layers = Int(py=golden.LAYERS)
    var layer = Int(py=golden.LAYER)
    var bufs = golden.cache_buffers(c)
    var codes = bufs[0]
    var scales = bufs[1]
    var codes_d = _to_device[.int8](ctx, codes)
    var scales_d = _to_device[.float16](ctx, scales)
    var lut_d = _to_device[.uint32](ctx, c.lut)
    var identity = getenv("GLM53_TOKEN_INDEXER_IDENTITY_REMAP") == "1"
    var mla_lut_d = _to_device[.uint32](
        ctx, c.identity_lut() if identity else c.mla_lut
    )
    var mla_pages = Int(py=c.mla_lut.shape[1])
    var freqs_d = _to_device[.float16](ctx, c.freqs)
    var max_pages = Int(py=c.lut.shape[1])
    for s in range(Int(py=c.nsteps)):
        var st = c.step(s)
        var total = Int(py=st["total"])
        var max_q = Int(py=st["max_seqlen_q"])
        var max_cache = Int(py=st["max_cache_length"])
        var q = st["q"]
        var q_d = _to_device[.float16](ctx, q)
        var k_d = _to_device[.float16](ctx, st["k"])
        var qs_d = _to_device[.float32](ctx, st["qs"])
        var iro_d = _to_device[.uint32](ctx, st["row_offsets"])
        var cl_d = _to_device[.uint32](ctx, st["cache_lengths"])
        ctx.synchronize()
        glm53_index_rope_store(
            ctx,
            q_d.unsafe_ptr().as_unsafe_any_origin(),
            k_d.unsafe_ptr().as_unsafe_any_origin(),
            freqs_d.unsafe_ptr().as_unsafe_any_origin(),
            iro_d.unsafe_ptr().as_unsafe_any_origin(),
            cl_d.unsafe_ptr().as_unsafe_any_origin(),
            codes_d.unsafe_ptr().as_unsafe_any_origin(),
            scales_d.unsafe_ptr().as_unsafe_any_origin(),
            lut_d.unsafe_ptr().as_unsafe_any_origin(),
            batch,
            total,
            max_pages,
            layers,
            layer,
        )
        if st["score"].__bool__() and total > 0:
            var mnp = glm53_index_mnp(max_cache + max_q)
            var scores = golden.buf(total, mnp, "float32")
            var selection = golden.buf(total, GLM53_INDEX_TOPK, "int32")
            var scores_d = _to_device[.float32](ctx, scores)
            var selection_d = _to_device[.int32](ctx, selection)
            glm53_index_score_topk[GLM53_INDEX_TOKEN_SEL_MAXC, 1](
                ctx,
                selection_d.unsafe_ptr().as_unsafe_any_origin(),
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
                mla_lut=mla_lut_d.unsafe_ptr().as_unsafe_any_origin(),
                mla_lut_stride=mla_pages,
                mla_blocks=Int(py=c.mla_blocks),
            )
            ctx.synchronize()
            _to_host(ctx, q_d, q)
            _to_host(ctx, scores_d, scores)
            _to_host(ctx, selection_d, selection)
            c.keep_step(s, q, scores, mnp, selection)
        ctx.synchronize()
        c.finish_step(s)

    _to_host(ctx, codes_d, codes)
    _to_host(ctx, scales_d, scales)
    c.check(codes, scales)
    return c.ok.__bool__()


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_token_indexer_golden")
    var all_ok = True
    var cases: List[String] = ["prefill_37"]
    var only = getenv("GLM53_TOKEN_INDEXER_CASES")
    if only:
        cases.clear()
        for name in only.split(","):
            cases.append(String(name))
    elif getenv("GLM53_TOKEN_INDEXER_SMOKE") != "1":
        cases += [
            "prefill_2053",
            "decode_2049",
            "decode_8192",
            "ragged",
            "long",
            "long_200k",
            "unmapped",
            "long_1m",
        ]
    with DeviceContext.qaic() as ctx:
        for name in cases:
            if not _run_case(ctx, golden, name):
                all_ok = False
    print("glm53 token indexer:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
