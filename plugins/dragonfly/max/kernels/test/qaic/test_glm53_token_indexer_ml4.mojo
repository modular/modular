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
# The token-level DSA indexer (`kpool` 1, 32 heads of 128, top 2048) at
# Mistral Large 4's two layer kinds, on one device, against
# `glm53_token_indexer_golden.py` through `ml4_token_indexer_golden.py`:
# `glm53_index_rope_store[rope_dim]` (64 on its rope layers, 0 on its NoPE
# layers, where nothing rotates), then the scorer and the select, whose
# output is read as request-local positions (an identity MLA page table), the
# form `attention.glm53.mla.sparse` takes.
#
# Cases, per rope width, smallest first: prefill of 37 and of 2053 tokens,
# decode steps at contexts 2047 to 2049 and 8190 to 8192, and a ragged batch
# of four (physical rows through a shuffled page table, as the golden checks
# them). The repeat case scores the last decode step of `decode_8192`
# `ML4_INDEXER_REPEATS` times in one device context, alternating two queries
# through one selection buffer; every selection must be bit-identical to the
# first one of its query.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_token_indexer_ml4.mojo.test
# Some cases only: --test_env=ML4_INDEXER_CASES=prefill_37 (comma separated,
# "repeat" is the repeat case); one rope width: --test_env=ML4_INDEXER_ROPES=0.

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
comptime ML4_INDEXER_REPEATS = 300


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](max(Int(py=array.size), 1))
    if Int(py=array.size) > 0:
        ctx.enqueue_copy(
            buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]()
        )
        # The copy reads `array` asynchronously, and a temporary array is
        # freed when this returns.
        ctx.synchronize()
    return buffer^


def _to_host[
    dtype: DType
](ctx: DeviceContext, buffer: DeviceBuffer[dtype], array: PythonObject) raises:
    ctx.enqueue_copy(array.ctypes.data.unsafe_get_as_pointer[dtype](), buffer)
    ctx.synchronize()


def _run_case[
    rope_dim: Int
](
    ctx: DeviceContext,
    golden: PythonObject,
    ml4: PythonObject,
    name: String,
    positions: Bool,
    repeats: Int,
) raises -> Bool:
    """Runs case `name` step by step and checks it. With `repeats` above 0,
    also scores its last step that many more times, alternating its query
    with a second one, and requires bit-identical selections."""
    var c: PythonObject
    if positions:
        c = ml4.positions_case(name)
    else:
        c = golden.case(name)
    var batch = Int(py=c.batch)
    var layers = Int(py=golden.LAYERS)
    var layer = Int(py=golden.LAYER)
    var bufs = golden.cache_buffers(c)
    var codes = bufs[0]
    var scales = bufs[1]
    var codes_d = _to_device[.int8](ctx, codes)
    var scales_d = _to_device[.float16](ctx, scales)
    var lut_d = _to_device[.uint32](ctx, c.lut)
    var mla_lut_d = _to_device[.uint32](ctx, c.mla_lut)
    var mla_pages = Int(py=c.mla_lut.shape[1])
    # No rope reads no freqs, but the launch maps every pointer argument, so
    # it gets a buffer of one vector.
    var freqs: PythonObject
    if rope_dim > 0:
        freqs = c.freqs
    else:
        freqs = Python.import_module("numpy").zeros(64, "float16")
    var freqs_d = _to_device[.float16](ctx, freqs)
    var max_pages = Int(py=c.lut.shape[1])
    var repeat_ok = True
    var nsteps = Int(py=c.nsteps)
    for s in range(nsteps):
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
        glm53_index_rope_store[rope_dim](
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
            var q_alt = Python.import_module("numpy").flip(q, 1).copy()
            var q_alt_d = _to_device[.float16](ctx, q_alt)

            var sel_p = selection_d.unsafe_ptr().as_unsafe_any_origin()
            var q_p = q_d.unsafe_ptr().as_unsafe_any_origin()
            var q_alt_p = q_alt_d.unsafe_ptr().as_unsafe_any_origin()
            var qs_p = qs_d.unsafe_ptr().as_unsafe_any_origin()
            var codes_p = codes_d.unsafe_ptr().as_unsafe_any_origin()
            var scales_p = scales_d.unsafe_ptr().as_unsafe_any_origin()
            var lut_p = lut_d.unsafe_ptr().as_unsafe_any_origin()
            var iro_p = iro_d.unsafe_ptr().as_unsafe_any_origin()
            var cl_p = cl_d.unsafe_ptr().as_unsafe_any_origin()
            var scores_p = scores_d.unsafe_ptr().as_unsafe_any_origin()
            var mla_lut_p = mla_lut_d.unsafe_ptr().as_unsafe_any_origin()
            var mla_blocks = Int(py=c.mla_blocks)

            @__allow_legacy_any_origin_fields
            def score(alt: Bool) raises {imm}:
                glm53_index_score_topk[GLM53_INDEX_TOKEN_SEL_MAXC, 1](
                    ctx,
                    sel_p,
                    q_alt_p if alt else q_p,
                    qs_p,
                    codes_p,
                    scales_p,
                    lut_p,
                    iro_p,
                    cl_p,
                    batch,
                    total,
                    max_q,
                    max_cache,
                    max_pages,
                    layers,
                    layer,
                    Optional[F32Ptr](scores_p),
                    mla_lut=mla_lut_p,
                    mla_lut_stride=mla_pages,
                    mla_blocks=mla_blocks,
                )
                ctx.synchronize()

            score(False)
            _to_host(ctx, q_d, q)
            _to_host(ctx, scores_d, scores)
            _to_host(ctx, selection_d, selection)
            c.keep_step(s, q, scores, mnp, selection)
            if repeats > 0 and s == nsteps - 1:
                var first = selection.copy()
                score(True)
                var first_alt = golden.buf(total, GLM53_INDEX_TOPK, "int32")
                _to_host(ctx, selection_d, first_alt)
                var differing = 0
                for i in range(repeats):
                    var alt = i % 2 == 0
                    score(alt)
                    var got = golden.buf(total, GLM53_INDEX_TOPK, "int32")
                    _to_host(ctx, selection_d, got)
                    if not ml4.bit_identical(
                        got, first_alt if alt else first
                    ).__bool__():
                        differing += 1
                repeat_ok = differing == 0
                print(
                    "ml4 indexer repeat rope_dim ",
                    rope_dim,
                    ": launches=",
                    repeats + 2,
                    " differing=",
                    differing,
                    " -> ",
                    "PASS" if repeat_ok else "FAIL",
                )
            # The launches read these through raw pointers.
            _ = q_d^
            _ = q_alt_d^
            _ = scores_d^
            _ = selection_d^
            _ = qs_d^
            _ = iro_d^
            _ = cl_d^
        ctx.synchronize()
        c.finish_step(s)

    _to_host(ctx, codes_d, codes)
    _to_host(ctx, scales_d, scales)
    _ = lut_d^
    _ = mla_lut_d^
    _ = freqs_d^
    c.check(codes, scales)
    return c.ok.__bool__() and repeat_ok


def _run_rope[
    rope_dim: Int
](
    ctx: DeviceContext,
    golden: PythonObject,
    ml4: PythonObject,
    cases: List[String],
) raises -> Bool:
    ml4.set_rope(rope_dim)
    print("rope_dim", rope_dim)
    var ok = True
    for name in cases:
        var run: Bool
        if name == "repeat":
            run = _run_case[rope_dim](
                ctx, golden, ml4, "decode_8192", True, ML4_INDEXER_REPEATS
            )
        else:
            run = _run_case[rope_dim](
                ctx, golden, ml4, name, name != "ragged", 0
            )
        if not run:
            ok = False
    return ok


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_token_indexer_golden")
    var ml4 = Python.import_module("ml4_token_indexer_golden")
    var cases: List[String] = [
        "prefill_37",
        "prefill_2053",
        "decode_2049",
        "decode_8192",
        "ragged",
        "repeat",
    ]
    var only = getenv("ML4_INDEXER_CASES")
    if only:
        cases.clear()
        for name in only.split(","):
            cases.append(String(name))
    var all_ok = True
    var ropes = getenv("ML4_INDEXER_ROPES", "0,64")
    var nope = False
    var rope = False
    for part in ropes.split(","):
        nope = nope or String(part) == "0"
        rope = rope or String(part) == "64"
    with DeviceContext.qaic() as ctx:
        if nope:
            if not _run_rope[0](ctx, golden, ml4, cases):
                all_ok = False
        if rope:
            if not _run_rope[64](ctx, golden, ml4, cases):
                all_ok = False
    print("ml4 token indexer:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
