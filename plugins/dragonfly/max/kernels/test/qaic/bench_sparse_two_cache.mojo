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
# Timing of the sparse two-cache ops (`attention/sparse_two_cache.mojo`) on one
# SoC at the TP8 shape (8 heads x 512): the index list, the window store and
# the attention, decode (one row per sequence, full 640-entry lists at a 16K
# context) and prefill (2048 rows from an empty cache, ratio 2). Mean time of
# `OUTER` launches after `WARMUP`; correctness is `test_sparse_two_cache.mojo`.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:bench_sparse_two_cache.mojo.test

from std.time import perf_counter_ns

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention.sparse_two_cache import (
    sparse_index_list,
    sparse_two_cache_attention,
    sparse_window_store,
)

comptime HEADS = 8
comptime DIM = 512
comptime PAGE = 128
comptime RATIO = 2
comptime WARMUP = 3
comptime OUTER = 20


def _fill[
    dtype: DType
](ctx: DeviceContext, n: Int, value: Scalar[dtype]) raises -> DeviceBuffer[
    dtype
]:
    # Varied values so no data-dependent shortcut applies.
    var host = List(
        length=n,
        fill_with=lambda (i: Int) {value} -> Scalar[dtype]: (
            value * Scalar[dtype](1 + i % 7)
        ),
    )
    var buffer = ctx.enqueue_create_buffer[dtype](n)
    ctx.enqueue_copy(buffer, host)
    ctx.synchronize()
    # This list's last use is an async copy; keep it alive past the sync.
    _ = host^
    return buffer^


def _bench(ctx: DeviceContext, batch: Int, q_len: Int, cache_len: Int) raises:
    var total = batch * q_len
    var end = cache_len + q_len
    var w_pages = (end + PAGE - 1) // PAGE
    var c_pages = (end // RATIO + PAGE - 1) // PAGE + 1
    var w_blocks = batch * w_pages
    var c_blocks = batch * c_pages

    var offsets = List(
        length=batch + 1,
        fill_with=lambda (b: Int) {q_len} -> UInt32: UInt32(b * q_len),
    )
    var lengths = List(length=batch, fill=UInt32(cache_len))
    var wlut = List(
        length=batch * w_pages, fill_with=lambda (i: Int) -> UInt32: UInt32(i)
    )
    var clut = List(
        length=batch * c_pages, fill_with=lambda (i: Int) -> UInt32: UInt32(i)
    )
    var selected = List(length=total * 512, fill=Int32(0))
    for t in range(total):
        var pos = cache_len + t % q_len
        var closed = (pos + 1) // RATIO
        for j in range(512):
            # Every other closed group, newest first: a scattered selection.
            var g = closed - 1 - 2 * j
            selected[t * 512 + j] = Int32(
                g * RATIO + RATIO - 1
            ) if j < closed // 2 and g >= 0 else Int32(-1)

    var w_elems = w_blocks * PAGE * DIM
    var c_elems = c_blocks * PAGE * DIM
    var window_d = _fill[.float16](ctx, w_elems, 0.01)
    var comp_d = _fill[.float16](ctx, c_elems, 0.02)
    var q_d = _fill[.float16](ctx, total * HEADS * DIM, 0.03)
    var out_d = ctx.enqueue_create_buffer[.float16](total * HEADS * DIM)
    var kv_d = _fill[.float16](ctx, total * DIM, 0.5)
    var gamma_d = _fill[.float16](ctx, DIM, 1.0)
    var freqs_d = _fill[.float32](ctx, end * 64, 0.1)
    var sinks_d = _fill[.float16](ctx, HEADS, 0.1)
    var idx_d = ctx.enqueue_create_buffer[.int32](total * 640)
    var off_d = ctx.enqueue_create_buffer[.uint32](batch + 1)
    var len_d = ctx.enqueue_create_buffer[.uint32](batch)
    var wlut_d = ctx.enqueue_create_buffer[.uint32](batch * w_pages)
    var clut_d = ctx.enqueue_create_buffer[.uint32](batch * c_pages)
    var sel_d = ctx.enqueue_create_buffer[.int32](total * 512)
    ctx.enqueue_copy(off_d, offsets)
    ctx.enqueue_copy(len_d, lengths)
    ctx.enqueue_copy(wlut_d, wlut)
    ctx.enqueue_copy(clut_d, clut)
    ctx.enqueue_copy(sel_d, selected)
    ctx.synchronize()

    var window_p = window_d.unsafe_ptr().as_unsafe_any_origin()
    var comp_p = comp_d.unsafe_ptr().as_unsafe_any_origin()
    var off_p = off_d.unsafe_ptr().as_unsafe_any_origin()
    var len_p = len_d.unsafe_ptr().as_unsafe_any_origin()
    var wlut_p = wlut_d.unsafe_ptr().as_unsafe_any_origin()
    var clut_p = clut_d.unsafe_ptr().as_unsafe_any_origin()
    var sel_p = sel_d.unsafe_ptr().as_unsafe_any_origin()
    var idx_p = idx_d.unsafe_ptr().as_unsafe_any_origin()
    var kv_p = kv_d.unsafe_ptr().as_unsafe_any_origin()
    var gamma_p = gamma_d.unsafe_ptr().as_unsafe_any_origin()
    var freqs_p = freqs_d.unsafe_ptr().as_unsafe_any_origin()
    var q_p = q_d.unsafe_ptr().as_unsafe_any_origin()
    var sinks_p = sinks_d.unsafe_ptr().as_unsafe_any_origin()
    var out_p = out_d.unsafe_ptr().as_unsafe_any_origin()

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def index_list() raises {imm}:
        sparse_index_list[True, RATIO](
            ctx,
            sel_p,
            wlut_p,
            clut_p,
            off_p,
            len_p,
            idx_p,
            batch,
            total,
            512,
            w_pages,
            1,
            0,
            c_pages,
            1,
            0,
        )

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def store() raises {imm}:
        sparse_window_store(
            ctx,
            kv_p,
            gamma_p,
            freqs_p,
            window_p,
            off_p,
            len_p,
            wlut_p,
            w_pages,
            1,
            0,
            batch,
            total,
            Float32(1e-20),
        )

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def attend() raises {imm}:
        sparse_two_cache_attention[HEADS](
            ctx,
            q_p,
            idx_p,
            sinks_p,
            window_p,
            comp_p,
            out_p,
            off_p,
            len_p,
            batch,
            total,
            Float16(0.044194173824159216),
        )

    var label = String(
        "batch=", batch, " rows/seq=", q_len, " cache=", cache_len
    )
    for _ in range(WARMUP):
        index_list()
    ctx.synchronize()
    var t0 = perf_counter_ns()
    for _ in range(OUTER):
        index_list()
    ctx.synchronize()
    print(
        "index_list   ",
        label,
        " us=",
        Float64(perf_counter_ns() - t0) / OUTER / 1e3,
    )

    for _ in range(WARMUP):
        store()
    ctx.synchronize()
    t0 = perf_counter_ns()
    for _ in range(OUTER):
        store()
    ctx.synchronize()
    print(
        "window_store ",
        label,
        " us=",
        Float64(perf_counter_ns() - t0) / OUTER / 1e3,
    )

    for _ in range(WARMUP):
        attend()
    ctx.synchronize()
    t0 = perf_counter_ns()
    for _ in range(OUTER):
        attend()
    ctx.synchronize()
    print(
        "two_cache    ",
        label,
        " us=",
        Float64(perf_counter_ns() - t0) / OUTER / 1e3,
    )

    # The launches above hold raw pointers: keep every buffer alive past them.
    _ = window_d^
    _ = comp_d^
    _ = q_d^
    _ = out_d^
    _ = kv_d^
    _ = gamma_d^
    _ = freqs_d^
    _ = sinks_d^
    _ = idx_d^
    _ = off_d^
    _ = len_d^
    _ = wlut_d^
    _ = clut_d^
    _ = sel_d^
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = offsets^
    _ = lengths^
    _ = wlut^
    _ = clut^
    _ = selected^


def main() raises:
    with DeviceContext.qaic() as ctx:
        _bench(ctx, 1, 1, 16383)
        _bench(ctx, 8, 1, 16383)
        _bench(ctx, 1, 2048, 0)
