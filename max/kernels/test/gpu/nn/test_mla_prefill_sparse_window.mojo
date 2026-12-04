# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Packed sliding-window sparse MLA prefill (SM100) against an fp64 oracle.

16 heads on the BF16 absorbed shape (qk 576 = 512 latent + 64 rope, v 512,
scale 1/16, a learned fp32 sink per head), a causal window of 512 keys per
query. The index rows are the graph's: position `p` reads positions
`max(p-511, 0) .. p`, valid entries first and `-1` after them, the layout the
decode kernels also read.

`--cells=` is a comma list of `lens:ctx`: `lens` is `+`-separated query
lengths of a ragged batch and `ctx` the cached tokens before each (one value
for all, or one per sequence). Each cell runs the packed entry
(`mla_sm100_prefill_sparse_window`) and the one-token-per-CTA kernel
(`mla_prefill_sparse`) on the same tensors. Both are checked against an fp64
oracle with the sink on sampled tokens (window edges, slices that cross the
first full window, pack boundaries, ragged ends), and every output row of the
packed kernel must match the other kernel's.
"""

from std.math import ceildiv, exp2, sqrt
from std.math.constants import log2e
from std.memory.alloc import unsafe_alloc
from std.utils.numerics import min_or_neg_inf

from max.gpu import *
from max.gpu.host import DeviceContext
from max.gpu.host.info import _is_sm10x_gpu
from internal_utils import arg_parse
from kv_cache.types import KVCacheStaticParams, PagedKVCacheCollection
from layout import Idx, TileTensor, row_major
from nn.attention.gpu.nvidia.sm100.mla_prefill_sparse_utils import (
    MLASparseConfig,
)
from nn.attention.gpu.nvidia.sm100.mla_prefill import (
    mla_sm100_prefill_sparse_window,
)
from nn.attention.gpu.nvidia.sm100.mla_prefill_sparse import mla_prefill_sparse

comptime HEADS = 16
comptime QK_DEPTH = 576
comptime V_DEPTH = 512
comptime PAGE_SIZE = 128
comptime KV_NUM_HEADS = 1
comptime SOFTMAX_SCALE = Float32(1.0) / Float32(16.0)
comptime WINDOW = 512
comptime ATOL = 0.02
comptime RTOL_L2 = 0.015
# The kernels differ by rounding only (the packed one reorders the
# reduction), well inside this bound; a dropped or extra key exceeds it.
comptime RTOL_L2_VS_INCUMBENT = 0.006


def mix64(x0: UInt64) -> UInt64:
    var x = x0
    x ^= x >> 30
    x *= 0xBF58476D1CE4E5B9
    x ^= x >> 27
    x *= 0x94D049BB133111EB
    x ^= x >> 31
    return x


def hashed(seed: Int, stream: UInt64, i: Int, std: Float32) -> Float32:
    """A deterministic value in [-1.73 std, 1.73 std], rounded to bf16."""
    var h = mix64(
        UInt64(seed) * 0x9E3779B97F4A7C15
        + stream * 0xD1B54A32D192ED03
        + UInt64(i)
    )
    var u = Float32(Int(h % 4001) - 2000) / 2000.0
    return (u * std * 1.7320508).cast[.bfloat16]().cast[.float32]()


def parse_ints(s: String, sep: String) raises -> List[Int]:
    var out = List[Int]()
    for part in s.split(sep):
        var t = part.strip()
        if t.byte_length() > 0:
            out.append(Int(t))
    return out^


def _gcd(a: Int, b: Int) -> Int:
    var x = a
    var y = b
    while y != 0:
        var t = y
        y = x % y
        x = t
    return x


struct Cell(Copyable):
    var lens: List[Int]
    var ctxs: List[Int]

    def __init__(out self, lens: List[Int], ctxs: List[Int]):
        self.lens = lens.copy()
        self.ctxs = ctxs.copy()


def parse_cells(s: String) raises -> List[Cell]:
    var out = List[Cell]()
    for cell in s.split(","):
        var t = cell.strip()
        if t.byte_length() == 0:
            continue
        var parts = t.split(":")
        var lens = parse_ints(String(parts[0]), "+")
        var ctxs = parse_ints(String(parts[1]), "+")
        if len(ctxs) == 1:
            var c = ctxs[0]
            ctxs = List[Int]()
            for _ in range(len(lens)):
                ctxs.append(c)
        if len(ctxs) != len(lens):
            raise Error("cell ", t, " needs one ctx or one per sequence")
        out.append(Cell(lens, ctxs))
    return out^


def slot_position(abs_pos: Int, i: Int) -> Int:
    """The cache position of index slot `i` of a query at `abs_pos`, or -1."""
    var p = max(abs_pos - (WINDOW - 1), 0) + i
    return p if p <= abs_pos else -1


def run_cell(cell: Cell, ctx: DeviceContext, seed: Int) raises -> Bool:
    var batch = len(cell.lens)
    var total_q = 0
    var max_len = 0
    var max_ctx = 0
    var q_start = List[Int]()
    var page_start = List[Int]()
    var total_pages = 0
    var max_pages = 0
    for b in range(batch):
        q_start.append(total_q)
        total_q += cell.lens[b]
        max_len = max(max_len, cell.lens[b])
        max_ctx = max(max_ctx, cell.ctxs[b])
        var kv_len = cell.ctxs[b] + cell.lens[b]
        page_start.append(total_pages)
        total_pages += ceildiv(kv_len, PAGE_SIZE)
        max_pages = max(max_pages, ceildiv(kv_len, PAGE_SIZE))
    print(t"seed {seed}: batch {batch} tokens {total_q} max_ctx {max_ctx}")

    comptime kv_params = KVCacheStaticParams(
        num_heads=KV_NUM_HEADS, head_size=QK_DEPTH, is_mla=True
    )
    var block_elems = total_pages * PAGE_SIZE * QK_DEPTH
    var lut_host = unsafe_alloc[UInt32](batch * max_pages)
    for i in range(batch * max_pages):
        lut_host[i] = UInt32(0)
    for b in range(batch):
        var kv_len = cell.ctxs[b] + cell.lens[b]
        var np = ceildiv(kv_len, PAGE_SIZE)
        var mult = 3
        while _gcd(mult, np) != 1:
            mult += 2
        for p in range(np):
            lut_host[b * max_pages + p] = UInt32(
                page_start[b] + (p * mult + 1) % np
            )

    var blocks_host = unsafe_alloc[Scalar[.bfloat16]](block_elems)
    for b in range(batch):
        var kv_len = cell.ctxs[b] + cell.lens[b]
        for t in range(kv_len):
            var block = Int(lut_host[b * max_pages + t // PAGE_SIZE])
            var base = (block * PAGE_SIZE + t % PAGE_SIZE) * QK_DEPTH
            var key = (page_start[b] * PAGE_SIZE + t) * QK_DEPTH
            for d in range(QK_DEPTH):
                blocks_host[base + d] = hashed(seed, 2, key + d, 0.5).cast[
                    .bfloat16
                ]()

    var q_elems = total_q * HEADS * QK_DEPTH
    var q_host = unsafe_alloc[Scalar[.bfloat16]](q_elems)
    for i in range(q_elems):
        q_host[i] = hashed(seed, 1, i, 1.5).cast[.bfloat16]()

    var sink_host = unsafe_alloc[Float32](HEADS)
    for h in range(HEADS):
        sink_host[h] = hashed(seed, 3, h, 1.5)

    var total_idx = total_q * WINDOW
    var idx_host = unsafe_alloc[UInt32](total_idx)
    for b in range(batch):
        for s in range(cell.lens[b]):
            var row = q_start[b] + s
            var a = cell.ctxs[b] + s
            for i in range(WINDOW):
                var p = slot_position(a, i)
                if p < 0:
                    idx_host[row * WINDOW + i] = UInt32(0xFFFFFFFF)
                else:
                    var block = Int(lut_host[b * max_pages + p // PAGE_SIZE])
                    idx_host[row * WINDOW + i] = UInt32(
                        block * PAGE_SIZE + p % PAGE_SIZE
                    )
    var topk_len_host = unsafe_alloc[UInt32](total_q)
    for i in range(total_q):
        topk_len_host[i] = UInt32(WINDOW)
    var offsets_host = unsafe_alloc[UInt32](batch + 1)
    offsets_host[0] = UInt32(0)
    for b in range(batch):
        offsets_host[b + 1] = UInt32(q_start[b] + cell.lens[b])

    var blocks_d = ctx.enqueue_create_buffer[.bfloat16](block_elems)
    var q_d = ctx.enqueue_create_buffer[.bfloat16](q_elems)
    var out_d = ctx.enqueue_create_buffer[.bfloat16](total_q * HEADS * V_DEPTH)
    var idx_d = ctx.enqueue_create_buffer[.uint32](total_idx)
    var topk_len_d = ctx.enqueue_create_buffer[.uint32](total_q)
    var lut_d = ctx.enqueue_create_buffer[.uint32](batch * max_pages)
    var cache_len_d = ctx.enqueue_create_buffer[.uint32](batch)
    var sink_d = ctx.enqueue_create_buffer[.float32](HEADS)
    var offsets_d = ctx.enqueue_create_buffer[.uint32](batch + 1)
    ctx.enqueue_copy(blocks_d, blocks_host)
    ctx.enqueue_copy(q_d, q_host)
    ctx.enqueue_copy(idx_d, idx_host)
    ctx.enqueue_copy(topk_len_d, topk_len_host)
    ctx.enqueue_copy(lut_d, lut_host)
    ctx.enqueue_copy(sink_d, sink_host)
    ctx.enqueue_copy(offsets_d, offsets_host)
    var cl_host = unsafe_alloc[UInt32](batch)
    for b in range(batch):
        # The cache length before the step, as the graph passes it: the
        # packed kernel reads a token's position from it.
        cl_host[b] = UInt32(cell.ctxs[b])
    ctx.enqueue_copy(cache_len_d, cl_host)
    out_d.enqueue_fill(0)
    ctx.synchronize()

    var blocks_tt = TileTensor(
        blocks_d,
        row_major(
            Int64(total_pages),
            Idx[1],
            Int64(1),
            Idx[PAGE_SIZE],
            Idx[kv_params.num_heads],
            Idx[kv_params.head_size],
        ),
    )
    var cache_lengths_tt = TileTensor(cache_len_d, row_major(Int64(batch)))
    var lut_tt = TileTensor(lut_d, row_major(Int64(batch), Int64(max_pages)))
    comptime Collection = PagedKVCacheCollection[
        .bfloat16,
        kv_params,
        PAGE_SIZE,
        MutAnyOrigin,
        ImmAnyOrigin,
        ImmAnyOrigin,
        MutAnyOrigin,
    ]
    var kv_collection = Collection(
        rebind[Collection.blocks_tt_type](blocks_tt.as_unsafe_any_origin()),
        cache_lengths_tt.as_imm().as_unsafe_any_origin(),
        lut_tt.as_imm().as_unsafe_any_origin(),
        UInt32(max_len),
        UInt32(max_ctx + max_len),
    )
    var kv_cache = kv_collection.get_key_cache(0)
    var q_tt = TileTensor(q_d, row_major((total_q, Idx[HEADS], Idx[QK_DEPTH])))
    var out_tt = TileTensor(
        out_d, row_major((total_q, Idx[HEADS], Idx[V_DEPTH]))
    )
    var indices_tt = TileTensor(idx_d, row_major(total_idx))
    var topk_lengths_tt = TileTensor(topk_len_d, row_major(total_q))
    var sink_ptr = Optional[ImmPointer[Float32, ImmAnyOrigin]](
        sink_d.unsafe_ptr().unsafe_bitcast[Float32]().as_unsafe_any_origin()
    )
    var offsets_ptr = Optional[ImmPointer[UInt32, ImmAnyOrigin]](
        offsets_d.unsafe_ptr().unsafe_bitcast[UInt32]().as_unsafe_any_origin()
    )

    comptime incumbent_config = MLASparseConfig[
        .bfloat16, b_topk_=64, cta_group_=1
    ](
        num_q_heads=HEADS,
        num_kv_heads=1,
        qk_depth=QK_DEPTH,
        v_depth=V_DEPTH,
        indices_stride=WINDOW,
        group=HEADS,
    )

    # ---- fp64 oracle on sampled tokens, computed once ----------------------
    var ref_row = List[Int]()
    var ref_head = List[Int]()
    var ref_vals = List[Float64]()
    var scale_log2e = Float64(SOFTMAX_SCALE) * Float64(log2e)
    for b in range(batch):
        var n = cell.lens[b]
        var picks = List[Int]()
        for s in [
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            62,
            63,
            64,
            65,
            127,
            128,
            511,
            512,
            513,
            515,
            516,
            1023,
            1024,
            2047,
            2048,
            2049,
            4093,
            4096,
        ]:
            if s < n:
                picks.append(s)
        for k in range(1, 7):
            var s = n - k
            if s >= 0:
                picks.append(s)
        # The tokens around the first full window, whose slices mix short and
        # full rows.
        for d in range(-9, 10):
            var s = WINDOW - 1 - cell.ctxs[b] + d
            if s >= 0 and s < n:
                picks.append(s)
        for k in range(8):
            var s = Int(
                mix64(UInt64(seed * 1315423911 + b * 977 + k)) % UInt64(n)
            )
            picks.append(s)
        for s in picks:
            var row = q_start[b] + s
            var a = cell.ctxs[b] + s
            var ps = List[Int]()
            for i in range(WINDOW):
                var p = slot_position(a, i)
                if p >= 0:
                    ps.append(p)
            var logits = List[Float64]()
            for h in range(HEADS):
                logits.clear()
                var mi = Float64(min_or_neg_inf[.float32]())
                var qb = (row * HEADS + h) * QK_DEPTH
                for pi in range(len(ps)):
                    var p = ps[pi]
                    var block = Int(lut_host[b * max_pages + p // PAGE_SIZE])
                    var kb = (block * PAGE_SIZE + p % PAGE_SIZE) * QK_DEPTH
                    var dot = Float64(0)
                    for d in range(QK_DEPTH):
                        dot += (
                            q_host[qb + d].cast[.float64]()
                            * blocks_host[kb + d].cast[.float64]()
                        )
                    var l = dot * scale_log2e
                    logits.append(l)
                    if l > mi:
                        mi = l
                var li = Float64(0)
                for i in range(len(logits)):
                    logits[i] = exp2(logits[i] - mi)
                    li += logits[i]
                var sink_arg = Float64(sink_host[h]) * Float64(log2e) - mi
                if sink_arg > Float64(-1000.0):
                    li += exp2(sink_arg)
                ref_row.append(row)
                ref_head.append(h)
                for d in range(V_DEPTH):
                    var acc = Float64(0)
                    for i in range(len(ps)):
                        var p = ps[i]
                        var block = Int(
                            lut_host[b * max_pages + p // PAGE_SIZE]
                        )
                        var kb = (block * PAGE_SIZE + p % PAGE_SIZE) * QK_DEPTH
                        acc += logits[i] * blocks_host[kb + d].cast[.float64]()
                    ref_vals.append(acc / li)

    var out_len = total_q * HEADS * V_DEPTH
    var out_host = unsafe_alloc[Scalar[.bfloat16]](out_len)
    var incumbent_host = unsafe_alloc[Scalar[.bfloat16]](out_len)

    # The outputs are small (a mean over hundreds of keys), so a lone dropped
    # or extra key moves a row by a few percent while staying under `ATOL`:
    # every sampled row is also gated on its relative L2 error.
    def compare(arm_name: StringLiteral) raises {imm} -> Bool:
        ctx.enqueue_copy(out_host, out_d)
        ctx.synchronize()
        var max_err = Float64(0)
        var max_rel = Float64(0)
        var bad = 0
        var nonfinite = 0
        for r in range(len(ref_row)):
            var ob = (ref_row[r] * HEADS + ref_head[r]) * V_DEPTH
            var diff2 = Float64(0)
            var want2 = Float64(0)
            for d in range(V_DEPTH):
                var want = ref_vals[r * V_DEPTH + d]
                var got = out_host[ob + d].cast[.float64]()
                var err = abs(got - want)
                if got != got or abs(got) > 1.0e30:
                    nonfinite += 1
                if err > max_err:
                    max_err = err
                if not (err <= ATOL):
                    bad += 1
                diff2 += err * err
                want2 += want * want
            if not (diff2 <= RTOL_L2 * RTOL_L2 * want2 + 1.0e-12):
                bad += 1
            max_rel = max(max_rel, sqrt(diff2 / (want2 + 1.0e-30)))
        var good = nonfinite == 0 and bad == 0
        var verdict = String("PASS") if good else String("FAIL")
        print(
            t"  {verdict} {arm_name}: max_err {max_err} max_rel {max_rel} bad"
            t" {bad} nonfinite {nonfinite} rows {len(ref_row)}"
        )
        return good

    out_d.enqueue_fill(0)
    ctx.synchronize()
    mla_prefill_sparse[
        config=incumbent_config,
        group=HEADS,
        q_depth=QK_DEPTH,
    ](
        out_tt,
        q_tt,
        kv_cache,
        indices_tt,
        topk_lengths_tt,
        sink_ptr,
        SOFTMAX_SCALE,
        Int32(WINDOW),
        ctx,
    )
    ctx.synchronize()
    var all_ok = compare("incumbent")
    ctx.enqueue_copy(incumbent_host, out_d)

    out_d.enqueue_fill(0)
    ctx.synchronize()
    mla_sm100_prefill_sparse_window[
        num_q_heads=HEADS,
        qk_depth=QK_DEPTH,
        v_depth=V_DEPTH,
        window=WINDOW,
    ](
        out_tt,
        q_tt,
        kv_cache,
        indices_tt,
        topk_lengths_tt,
        sink_ptr,
        SOFTMAX_SCALE,
        offsets_ptr,
        batch,
        ctx,
    )
    ctx.synchronize()
    all_ok = compare("packed") and all_ok

    # Every row of the packed output against the other kernel's, not only the
    # sampled rows the oracle covers.
    var row_len = HEADS * V_DEPTH
    var worst_rel = Float64(0)
    var rows_off = 0
    for r in range(total_q):
        var diff2 = Float64(0)
        var want2 = Float64(0)
        for i in range(row_len):
            var want = incumbent_host[r * row_len + i].cast[.float64]()
            var got = out_host[r * row_len + i].cast[.float64]()
            diff2 += (got - want) * (got - want)
            want2 += want * want
        var rel = sqrt(diff2 / (want2 + 1.0e-30))
        worst_rel = max(worst_rel, rel)
        if not (rel <= RTOL_L2_VS_INCUMBENT):
            rows_off += 1
    var vs_ok = rows_off == 0
    var vs_verdict = String("PASS") if vs_ok else String("FAIL")
    print(
        t"  {vs_verdict} packed vs incumbent: max_rel {worst_rel} rows_off"
        t" {rows_off} rows {total_q}"
    )
    all_ok = vs_ok and all_ok

    blocks_host.unsafe_free()
    q_host.unsafe_free()
    out_host.unsafe_free()
    incumbent_host.unsafe_free()
    idx_host.unsafe_free()
    lut_host.unsafe_free()
    topk_len_host.unsafe_free()
    sink_host.unsafe_free()
    offsets_host.unsafe_free()
    cl_host.unsafe_free()
    _ = blocks_d^
    _ = q_d^
    _ = out_d^
    _ = idx_d^
    _ = lut_d^
    _ = sink_d^
    _ = topk_len_d^
    _ = cache_len_d^
    _ = offsets_d^
    return all_ok


def main() raises:
    with DeviceContext() as ctx:
        comptime if ctx.target.is_nvidia_gpu() and _is_sm10x_gpu(
            ctx.default_device_info
        ):
            var seeds = parse_ints(arg_parse("seeds", String("1")), ",")
            var cells = parse_cells(
                arg_parse(
                    "cells",
                    String(
                        "300:0,700+1+129+37:100,8+7+6+5+4+3+2+1:509,"
                        "8+700+1+13:509+0+1000+505"
                    ),
                )
            )
            var all_ok = True
            for seed in seeds:
                for c in cells:
                    all_ok = run_cell(c, ctx, seed) and all_ok
            if not all_ok:
                raise Error("CHECK FAILED")
