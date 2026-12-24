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
# The compressed-key indexer (DeepSeek-V4.1's: keys that close 1 or 2 tokens,
# top 512) on one SoC, in model order: key store, query prep, score and
# select. `csa_indexer_golden.py` fills each request's earlier keys and
# checks the stored keys and rotated queries against float64, each row's
# selection format (closing positions, -1 after the kept keys, only visible
# keys), that no kept key loses to a dropped one by more than twice the row's
# score error, and the top-512 overlap with the float reference. Cases go
# from one row to a 35001-key row (the select's chunk-and-merge path).
# CSA_INDEXER_CASES (comma-separated names) runs only those.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_csa_indexer.mojo.test

from std.os import getenv
from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.indexer import (
    CSA_INDEX_TOPK,
    F32Ptr,
    csa_index_key_store,
    csa_index_q_prepare,
    csa_index_score_topk,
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


def _run[
    ratio: Int
](ctx: DeviceContext, golden: PythonObject, c: PythonObject) raises -> Bool:
    var batch = Int(py=c.batch)
    var total = Int(py=c.total)
    var layers = Int(py=golden.LAYERS)
    var layer = Int(py=golden.LAYER)
    var max_pages = Int(py=c.max_pages)
    var max_q = Int(py=c.max_q)
    var max_cache = Int(py=c.max_cache)
    var keys = (max_cache + max_q) // ratio
    var codes_d = _to_device[.int8](ctx, c.codes)
    var scales_d = _to_device[.float16](ctx, c.scales)
    var lut_d = _to_device[.uint32](ctx, c.lut)
    var freqs_d = _to_device[.float32](ctx, c.freqs)
    var wk_d = _to_device[.float16](ctx, c.wk)
    var norm_d = _to_device[.float16](ctx, c.knorm)
    var latent_d = _to_device[.float16](ctx, c.latent)
    var q_d = _to_device[.float16](ctx, c.q)
    var w_d = _to_device[.float16](ctx, c.w)
    var iro_d = _to_device[.uint32](ctx, c.offsets)
    var cl_d = _to_device[.uint32](ctx, c.cache_lengths)
    var np = Python.import_module("numpy")
    var q_rot = golden.zeros(Python.tuple(total, 32, 128), "float16")
    var qs = golden.zeros(Python.tuple(total, 32), "float32")
    var selected = golden.zeros(Python.tuple(total, CSA_INDEX_TOPK), "int32")
    var mnp = Int(py=golden.mnp(keys))
    var scores = golden.zeros(Python.tuple(total, mnp), "float32")
    var q_rot_d = _to_device[.float16](ctx, q_rot)
    var qs_d = _to_device[.float32](ctx, qs)
    var sel_d = _to_device[.int32](ctx, selected)
    var scores_d = _to_device[.float32](ctx, scores)
    ctx.synchronize()
    csa_index_key_store[ratio](
        ctx,
        latent_d.unsafe_ptr().as_unsafe_any_origin(),
        wk_d.unsafe_ptr().as_unsafe_any_origin(),
        norm_d.unsafe_ptr().as_unsafe_any_origin(),
        freqs_d.unsafe_ptr().as_unsafe_any_origin(),
        iro_d.unsafe_ptr().as_unsafe_any_origin(),
        cl_d.unsafe_ptr().as_unsafe_any_origin(),
        codes_d.unsafe_ptr().as_unsafe_any_origin(),
        scales_d.unsafe_ptr().as_unsafe_any_origin(),
        lut_d.unsafe_ptr().as_unsafe_any_origin(),
        batch,
        max_pages,
        layers,
        layer,
        Float32(py=golden.EPS),
    )
    csa_index_q_prepare(
        ctx,
        q_rot_d.unsafe_ptr().as_unsafe_any_origin(),
        qs_d.unsafe_ptr().as_unsafe_any_origin(),
        q_d.unsafe_ptr().as_unsafe_any_origin(),
        w_d.unsafe_ptr().as_unsafe_any_origin(),
        freqs_d.unsafe_ptr().as_unsafe_any_origin(),
        iro_d.unsafe_ptr().as_unsafe_any_origin(),
        cl_d.unsafe_ptr().as_unsafe_any_origin(),
        batch,
    )
    csa_index_score_topk[ratio](
        ctx,
        sel_d.unsafe_ptr().as_unsafe_any_origin(),
        q_rot_d.unsafe_ptr().as_unsafe_any_origin(),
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
    ctx.synchronize()
    _to_host(ctx, codes_d, c.codes)
    _to_host(ctx, scales_d, c.scales)
    _to_host(ctx, q_rot_d, q_rot)
    _to_host(ctx, qs_d, qs)
    _to_host(ctx, sel_d, selected)
    _to_host(ctx, scores_d, scores)
    _ = np
    c.check(c.codes, c.scales, q_rot, qs, selected, scores)
    return c.ok.__bool__()


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("csa_indexer_golden")
    var names = golden.names()
    var only = getenv("CSA_INDEXER_CASES")
    if only:
        names = Python.str(only).split(",")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        for name in names:
            var c = golden.case(name)
            var ok: Bool
            if Int(py=c.ratio) == 1:
                ok = _run[1](ctx, golden, c)
            else:
                ok = _run[2](ctx, golden, c)
            all_ok = all_ok and ok
    print("csa indexer:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
