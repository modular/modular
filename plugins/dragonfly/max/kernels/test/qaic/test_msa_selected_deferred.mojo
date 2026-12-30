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
# Correctness: the QSA selected-token attention in deferred-KV mode vs
# pointer mode.
#
# Every case runs the SAME inputs through `msa_selected_attention_dispatch`
# with the pool as a launch-mapped pointer and with it as a `DeferredBuffer`
# the launch maps none of, and requires bit-identical outputs: the mapping
# changes where the DMA reads come from, not the math. Covers decode-sized
# launches (the key-split path), prefill chunks, selections scattered across
# pages, and batch > 1.

from std.math import ceildiv, sqrt as std_sqrt
from std.sys import exit

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max.mapping import DeferredBuffer

from builtin_kernels.qaic.attention.msa_prefill import (
    msa_selected_attention_dispatch,
)
from builtin_kernels.qaic.kv_cache.deferred import (
    KV_MAP_GRANULE_BYTES,
    KV_PAGE_MAP_WINDOW_BYTES,
)


comptime LUT_CONTIGUOUS: Int = 0
comptime LUT_SCATTERED: Int = 1
# One block every `SPREAD_STRIDE` (16.5 MiB of 512 KiB blocks), so each page
# sits in a granule of its own.
comptime LUT_SPREAD: Int = 2
comptime SPREAD_STRIDE: Int = 33


struct Rng:
    """A tiny deterministic LCG, so the test needs no shared helpers."""

    var s: UInt32

    def __init__(out self, seed: UInt32):
        self.s = seed

    def next_unit(mut self) -> Float32:
        self.s = self.s * UInt32(1103515245) + UInt32(12345)
        return Float32((self.s >> 8) & UInt32(0xFFFF)) / Float32(65535.0)


def run_selected_deferred_vs_ptr[
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    batch_size: Int,
    sel_width: Int,
    sel_stride: Int,
    page_size: Int,
    num_layers: Int,
    layer_idx: Int,
    lut_kind: Int,
    map_budget: Int = KV_PAGE_MAP_WINDOW_BYTES,
](
    ctx: DeviceContext,
    q_lens: Array[Int, batch_size],
    cache_lens: Array[Int, batch_size],
    seed: UInt32,
    label: String,
) raises -> Bool:
    """Runs one selected-attention shape in both modes and bit-compares."""
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    comptime group = H // Hkv

    var total_q = 0
    for b in range(batch_size):
        total_q += q_lens[b]
    var max_pages = 0
    for b in range(batch_size):
        max_pages = max(
            max_pages, ceildiv(cache_lens[b] + q_lens[b], page_size)
        )
    var num_blocks = (
        batch_size
        * max_pages
        * (SPREAD_STRIDE if lut_kind == LUT_SPREAD else 2)
    )

    var q_offsets_host = List(length=batch_size + 1, fill=UInt32(0))
    for b in range(batch_size):
        q_offsets_host[b + 1] = q_offsets_host[b] + UInt32(q_lens[b])

    # The page table: contiguous rows name consecutive blocks; scattered rows
    # name every other block, so no two adjacent entries are consecutive.
    var lut_host = List(length=batch_size * max_pages, fill=UInt32(0))
    for b in range(batch_size):
        var pages_b = ceildiv(cache_lens[b] + q_lens[b], page_size)
        for p in range(pages_b):
            var block: Int
            comptime if lut_kind == LUT_CONTIGUOUS:
                block = b * max_pages + p
            elif lut_kind == LUT_SPREAD:
                block = (b * max_pages + p) * SPREAD_STRIDE
            else:
                block = b * 2 * max_pages + 2 * p
            lut_host[b * max_pages + p] = UInt32(block)

    # The selection: every `sel_stride`-th position of each query's visible
    # span, so runs coalesce within pages; the count leaves the tail padded.
    var sel_host = List(length=total_q * sel_width, fill=Int32(-1))
    var counts_host = List(length=total_q, fill=Int32(0))
    var rng = Rng(seed)
    for b in range(batch_size):
        for i in range(q_lens[b]):
            var row = Int(q_offsets_host[b]) + i
            var visible = cache_lens[b] + i + 1
            var count = min(ceildiv(visible, sel_stride), sel_width)
            counts_host[row] = Int32(count)
            for c in range(count):
                sel_host[row * sel_width + c] = Int32(c * sel_stride)

    var q_elems = total_q * H * D
    var kv_elems = num_blocks * 2 * num_layers * page_size * Hkv * D
    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_host = List(length=kv_elems, fill=Float16(0))
    for i in range(q_elems):
        q_host[i] = Float16(rng.next_unit() - 0.5)
    for i in range(kv_elems):
        kv_host[i] = Float16(rng.next_unit() - 0.5)

    var q_d = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv_d = ctx.enqueue_create_buffer[.float16](kv_elems)
    var o_ptr_d = ctx.enqueue_create_buffer[.float16](q_elems)
    var o_def_d = ctx.enqueue_create_buffer[.float16](q_elems)
    var qoffs_d = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var lut_d = ctx.enqueue_create_buffer[.uint32](batch_size * max_pages)
    var sel_d = ctx.enqueue_create_buffer[.int32](total_q * sel_width)
    var counts_d = ctx.enqueue_create_buffer[.int32](total_q)
    ctx.enqueue_copy(q_d, q_host)
    ctx.enqueue_copy(kv_d, kv_host)
    ctx.enqueue_copy(qoffs_d, q_offsets_host)
    ctx.enqueue_copy(lut_d, lut_host)
    ctx.enqueue_copy(sel_d, sel_host)
    ctx.enqueue_copy(counts_d, counts_host)
    ctx.synchronize()

    var scale = Float32(1) / std_sqrt(Float32(D))
    msa_selected_attention_dispatch[
        num_q_heads=H,
        num_kv_heads=Hkv,
        head_dim=D,
        group=group,
        max_selection_width=sel_width,
    ](
        o_ptr_d.unsafe_ptr().as_unsafe_any_origin(),
        q_d.unsafe_ptr().as_unsafe_any_origin(),
        qoffs_d.unsafe_ptr().as_unsafe_any_origin(),
        sel_d.unsafe_ptr().as_unsafe_any_origin(),
        counts_d.unsafe_ptr().as_unsafe_any_origin(),
        kv_d.unsafe_ptr().as_unsafe_any_origin(),
        lut_d.unsafe_ptr().as_unsafe_any_origin(),
        total_q,
        batch_size,
        sel_width,
        page_size,
        max_pages,
        num_layers,
        layer_idx,
        scale,
        ctx,
    )
    msa_selected_attention_dispatch[
        num_q_heads=H,
        num_kv_heads=Hkv,
        head_dim=D,
        group=group,
        max_selection_width=sel_width,
        deferred_kv=True,
        kv_map_budget_bytes=map_budget,
    ](
        o_def_d.unsafe_ptr().as_unsafe_any_origin(),
        q_d.unsafe_ptr().as_unsafe_any_origin(),
        qoffs_d.unsafe_ptr().as_unsafe_any_origin(),
        sel_d.unsafe_ptr().as_unsafe_any_origin(),
        counts_d.unsafe_ptr().as_unsafe_any_origin(),
        # The pool pointer is a never-read dangling stand-in, exactly as
        # the fixed registration passes it: the launch maps every live
        # allocation it is handed, and a body that read through the pointer
        # would fault. The pool itself arrives as a `DeferredBuffer` the
        # launch maps none of.
        Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
        lut_d.unsafe_ptr().as_unsafe_any_origin(),
        total_q,
        batch_size,
        sel_width,
        page_size,
        max_pages,
        num_layers,
        layer_idx,
        scale,
        ctx,
        DeferredBuffer[DType.float16](
            unsafe_device_ptr=kv_d.unsafe_ptr().as_unsafe_any_origin(),
            count=kv_elems,
        ),
    )
    ctx.synchronize()

    var o_ptr_host = List(length=q_elems, fill=Float16(0))
    var o_def_host = List(length=q_elems, fill=Float16(0))
    ctx.enqueue_copy(o_ptr_host, o_ptr_d)
    ctx.enqueue_copy(o_def_host, o_def_d)
    ctx.synchronize()

    var mismatches = 0
    for i in range(q_elems):
        if o_ptr_host[i].to_bits() != o_def_host[i].to_bits():
            mismatches += 1
    var ok = mismatches == 0
    print(
        "  ",
        label,
        ": bit_mismatches=",
        mismatches,
        " PASS" if ok else " FAIL",
    )
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = kv_host^
    _ = o_ptr_host^
    _ = o_def_host^
    return ok


def main() raises:
    print("== test_msa_selected_deferred: deferred vs pointer ==")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        # Decode-sized: one query over a deep cache, the key-split path.
        var q_a = Array[Int, 1](fill=1)
        var cache_a = Array[Int, 1](fill=1920)
        all_ok = all_ok and run_selected_deferred_vs_ptr[
            8, 2, 256, 1, 64, 32, 128, 3, 1, LUT_CONTIGUOUS
        ](ctx, q_a, cache_a, UInt32(0x5EED4001), String("decode split"))

        # A prefill chunk: 64 queries, selections spanning many pages.
        var q_b = Array[Int, 1](fill=64)
        var cache_b = Array[Int, 1](fill=1920)
        all_ok = all_ok and run_selected_deferred_vs_ptr[
            8, 2, 256, 1, 128, 16, 128, 2, 1, LUT_CONTIGUOUS
        ](ctx, q_b, cache_b, UInt32(0x5EED4002), String("prefill chunk"))

        # A scattered page table: one run per page, more maps than slots.
        var q_c = Array[Int, 1](fill=8)
        var cache_c = Array[Int, 1](fill=2048)
        all_ok = all_ok and run_selected_deferred_vs_ptr[
            8, 2, 256, 1, 96, 8, 128, 2, 1, LUT_SCATTERED
        ](ctx, q_c, cache_c, UInt32(0x5EED4003), String("scattered table"))

        # Two sequences of different lengths, one KV head (the QSA shape).
        var q_d: Array[Int, 2] = [4, 2]
        var cache_d: Array[Int, 2] = [1024, 512]
        all_ok = all_ok and run_selected_deferred_vs_ptr[
            4, 1, 128, 2, 64, 4, 128, 2, 1, LUT_CONTIGUOUS
        ](ctx, q_d, cache_d, UInt32(0x5EED4004), String("batch 2"))

        # Whole items: 16 queries (32 items, past the key-split bound) whose
        # 64-key selections sit one key per page on 64 scattered pages. The
        # pages share a few granule windows; the large test covers eviction.
        var q_e = Array[Int, 1](fill=16)
        var cache_e = Array[Int, 1](fill=8064)
        all_ok = all_ok and run_selected_deferred_vs_ptr[
            8, 2, 256, 1, 64, 128, 128, 2, 1, LUT_SCATTERED
        ](ctx, q_e, cache_e, UInt32(0x5EED4005), String("scattered items"))

        # A granule cap of 8 under tiles that touch 16 granules: the tile is
        # waited in pieces.
        var q_f = Array[Int, 1](fill=16)
        var cache_f = Array[Int, 1](fill=2048)
        all_ok = all_ok and run_selected_deferred_vs_ptr[
            8,
            2,
            256,
            1,
            16,
            128,
            128,
            2,
            1,
            LUT_SPREAD,
            8 * KV_MAP_GRANULE_BYTES,
        ](ctx, q_f, cache_f, UInt32(0x5EED4006), String("granule pieces"))
    if not all_ok:
        print("FAIL")
        exit(1)
    print("PASS")
