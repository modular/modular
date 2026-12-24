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

# Per-stage profiling bench for fa_decode_hvx_ragged_paged.
#
# Drives the kernel with `instrumented=True` so it stamps PCYCLE values into
# a DDR buffer at 6 points: kernel entry, after metadata-DMA barrier, end of
# each batch (up to 4), and kernel exit. Reports per-NSP per-stage cycle
# deltas to attribute wall-clock time across the kernel.
#
# Shape: Gemma 4 sliding-window decode mixed-kv [1024, 2048, 1536, 4096]
# at B=4, H=32, Hkv=8, D=256, page_size=128. Same shape PR 7.10 lost on.

from max.gpu.host import Dim
from std.math import ceildiv, sqrt as std_sqrt
from std.time import perf_counter_ns

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention.fa_decode_hvx_ragged_paged import (
    fa_decode_hvx_ragged_paged,
    TS_SLOTS_PER_CORE,
    TILE_TS_SLOTS_PER_CORE,
    MAX_PROFILED_TILES,
    TILE_TS_STAMPS,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qaic_max.target import NPU_ALL_THREADS


comptime OUTER = 20
comptime WARMUP = 3


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_unit(mut self) -> Float32:
        return Float32(Int(self.next_u32() & 0xFFFF)) / Float32(65536.0)


def fa_paged_decode_profile_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int = 0,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin],
    tile_ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin],
):
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    fa_decode_hvx_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        instrumented=True,
    ](
        q,
        kv_blocks,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        ts_buf=ts_buf,
        tile_ts_buf=tile_ts_buf,
    )


def profile_shape[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    batch_size: Int,
    local_window: Int = 0,
](
    ctx: DeviceContext,
    kv_lens: Array[Int, batch_size],
    seed: UInt32,
    label: String,
) raises:
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    var q_len = 1
    var num_layers = 1
    var max_kv = 0
    for b in range(batch_size):
        if kv_lens[b] > max_kv:
            max_kv = kv_lens[b]
    var max_pages_per_seq = ceildiv(max_kv, page_size)
    var num_blocks = max_pages_per_seq * batch_size

    var total_q = q_len * batch_size
    var q_elems = total_q * H * D
    var kv_blocks_elems = num_blocks * 2 * num_layers * page_size * Hkv * D
    var o_elems = total_q * H * D
    var ts_elems = num_cores * TS_SLOTS_PER_CORE

    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_blocks_host = List(length=kv_blocks_elems, fill=Float16(0))
    var o_host = List(length=o_elems, fill=Float16(0))
    # Sentinel — any slot still holding this at end means "kernel did not
    # reach that point" (e.g., an early-return core or kvi beyond MAX).
    var ts_host = List(length=ts_elems, fill=UInt64(0xFEEDFACE))
    var tile_ts_elems = num_cores * TILE_TS_SLOTS_PER_CORE
    var tile_ts_host = List(length=tile_ts_elems, fill=UInt64(0xFEEDFACE))
    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_host[i] = Float16((rng.next_unit() - 0.5))
    for i in range(kv_blocks_elems):
        kv_blocks_host[i] = Float16((rng.next_unit() - 0.5))

    var q_offsets_host = List(length=batch_size + 1, fill=UInt32(0))
    q_offsets_host[0] = UInt32(0)
    for b in range(batch_size):
        q_offsets_host[b + 1] = q_offsets_host[b] + UInt32(q_len)
    var cache_lengths_host = List(
        length=batch_size,
        fill_with=lambda (b: Int) {imm} -> UInt32: UInt32(kv_lens[b] - q_len),
    )
    var lut_host = List(
        length=batch_size * max_pages_per_seq,
        fill_with=lambda (i: Int) -> UInt32: UInt32(i),
    )

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv_dev = ctx.enqueue_create_buffer[.float16](kv_blocks_elems)
    var o_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    var qoff_dev = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clen_dev = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](
        batch_size * max_pages_per_seq
    )
    var ts_dev = ctx.enqueue_create_buffer[.uint64](ts_elems)
    var tile_ts_dev = ctx.enqueue_create_buffer[.uint64](tile_ts_elems)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_dev, kv_blocks_host)
    ctx.enqueue_copy(o_dev, o_host)
    ctx.enqueue_copy(qoff_dev, q_offsets_host)
    ctx.enqueue_copy(clen_dev, cache_lengths_host)
    ctx.enqueue_copy(lut_dev, lut_host)
    ctx.enqueue_copy(ts_dev, ts_host)
    ctx.enqueue_copy(tile_ts_dev, tile_ts_host)
    ctx.synchronize()

    comptime fa_fn = fa_paged_decode_profile_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        local_window=local_window,
    ]
    var fa_compiled = ctx.compile_function[fa_fn]()

    for _ in range(WARMUP):
        ctx.enqueue_function(
            fa_compiled,
            q_dev,
            kv_dev,
            o_dev,
            qoff_dev,
            clen_dev,
            lut_dev,
            max_pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            ts_dev,
            tile_ts_dev,
            grid_dim=Dim(num_cores),
            block_dim=Dim(NPU_ALL_THREADS),
        )
    ctx.synchronize()

    var t0 = perf_counter_ns()
    for _ in range(OUTER):
        ctx.enqueue_function(
            fa_compiled,
            q_dev,
            kv_dev,
            o_dev,
            qoff_dev,
            clen_dev,
            lut_dev,
            max_pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            ts_dev,
            tile_ts_dev,
            grid_dim=Dim(num_cores),
            block_dim=Dim(NPU_ALL_THREADS),
        )
    ctx.synchronize()
    var fa_ns = Int(perf_counter_ns() - t0) // OUTER

    # Grab timestamps from the LAST iteration.
    ctx.enqueue_copy(ts_host, ts_dev)
    ctx.enqueue_copy(tile_ts_host, tile_ts_dev)
    ctx.synchronize()

    print()
    print(
        "==",
        label,
        " B=",
        batch_size,
        " H=",
        H,
        " Hkv=",
        Hkv,
        " D=",
        D,
        " kv_lens=",
    )
    for b in range(batch_size):
        print("    [", b, "] =", kv_lens[b])
    print("    avg wall-clock per call =", fa_ns, "ns")
    print()
    print("  core | entry  | meta   | b0     | b1     | b2     | b3     | exit")
    print("       |        | -entry | -meta  | -b0    | -b1    | -b2    | -b3")
    print(
        "  -----+--------+--------+--------+--------+--------+--------+-------"
    )

    # Per-core deltas: entry baseline, then meta - entry, b0 - meta, ...
    for c in range(num_cores):
        var base = c * TS_SLOTS_PER_CORE
        var t_entry = ts_host[base + 0]
        var t_meta = ts_host[base + 1]
        var t_b0 = ts_host[base + 2]
        var t_b1 = ts_host[base + 3]
        var t_b2 = ts_host[base + 4]
        var t_b3 = ts_host[base + 5]
        var t_exit = ts_host[base + 6]

        # In cycles. Print as integers.
        var d_meta = Int(t_meta - t_entry)
        var d_b0 = Int(t_b0 - t_meta)
        var d_b1 = Int(t_b1 - t_b0)
        var d_b2 = Int(t_b2 - t_b1)
        var d_b3 = Int(t_b3 - t_b2)
        var d_exit = Int(t_exit - t_b3)

        print(
            "  ",
            c,
            "  | entry  |",
            d_meta,
            "|",
            d_b0,
            "|",
            d_b1,
            "|",
            d_b2,
            "|",
            d_b3,
            "|",
            d_exit,
        )

    # Per-stage range across cores (min/max). Indicates straggler imbalance.
    print()
    print("  per-stage min/max across", num_cores, "NSPs (cycles):")
    var stage_names: Array[String, 6] = [
        String("meta-entry"),
        String("b0-meta"),
        String("b1-b0"),
        String("b2-b1"),
        String("b3-b2"),
        String("exit-b3"),
    ]
    for s in range(6):
        var vmin: Int = 0x7FFFFFFFFFFFFFFF
        var vmax: Int = -0x7FFFFFFFFFFFFFFF
        for c in range(num_cores):
            var base = c * TS_SLOTS_PER_CORE
            var a = ts_host[base + s + 0]
            var b = ts_host[base + s + 1]
            var d = Int(b - a)
            if d < vmin:
                vmin = d
            if d > vmax:
                vmax = d
        print("    ", stage_names[s], " min=", vmin, " max=", vmax)

    # ---- Per-tile breakdown (single batch — uses tile_ts_host) ----
    # Tile data is only stamped for b==0 (first batch). For B>1, only the
    # first batch's tiles are profiled.
    var num_tiles_b0 = (kv_lens[0] + 127) // 128
    if num_tiles_b0 > MAX_PROFILED_TILES:
        num_tiles_b0 = MAX_PROFILED_TILES

    print()
    print(
        "  ---- per-tile (batch 0, kv=",
        kv_lens[0],
        ", BN=128 -> ",
        num_tiles_b0,
        " tiles) ----",
    )
    print("  tile | dma_wait | score_h0 | softpv_h0 | tail_cy | total_cy")
    print("  -----+----------+----------+-----------+---------+---------")

    # Aggregate across cores: average each metric. Per-tile slot layout:
    #   slot 0: tile entry, slot 1: after DMA barrier,
    #   slot 2: after gi==0 score, slot 3: after gi==0 softmax+PV.
    # Tail_cy = total - (dma_wait + score_h0 + softpv_h0) covers the
    # remaining heads' work (gi >= 1) plus the post-tile barrier and the
    # next-tile DMA submit.
    for t in range(num_tiles_b0):
        var sum_wait: Int = 0
        var sum_score: Int = 0
        var sum_softpv: Int = 0
        var sum_total: Int = 0
        for c in range(num_cores):
            var base = c * TILE_TS_SLOTS_PER_CORE
            var s0 = tile_ts_host[base + t * TILE_TS_STAMPS + 0]
            var s1 = tile_ts_host[base + t * TILE_TS_STAMPS + 1]
            var s2 = tile_ts_host[base + t * TILE_TS_STAMPS + 2]
            var s3 = tile_ts_host[base + t * TILE_TS_STAMPS + 3]
            sum_wait += Int(s1 - s0)
            sum_score += Int(s2 - s1)
            sum_softpv += Int(s3 - s2)
            var t_next_entry: UInt64 = s3
            if t + 1 < num_tiles_b0:
                t_next_entry = tile_ts_host[base + (t + 1) * TILE_TS_STAMPS + 0]
            sum_total += Int(t_next_entry - s0)
        var avg_wait = sum_wait // num_cores
        var avg_score = sum_score // num_cores
        var avg_softpv = sum_softpv // num_cores
        var avg_total = sum_total // num_cores
        var avg_tail = avg_total - (avg_wait + avg_score + avg_softpv)
        print(
            "   ",
            t,
            "  | ",
            avg_wait,
            " | ",
            avg_score,
            " | ",
            avg_softpv,
            " | ",
            avg_tail,
            " | ",
            avg_total,
        )

    # ---- ASCII overlap diagram ----
    # One row per tile, scaled so the longest tile = 80 chars wide.
    # 'D' = DMA-wait cycles (HVX waiting at barrier), '#' = HVX compute.
    print()
    print(
        "  ---- overlap diagram (avg across",
        num_cores,
        "NSPs, 1 char ~= equal cycles)",
        "----",
    )
    print("  legend: D=DMA-wait (HVX idle), #=HVX compute, . = filler")
    var max_total: Int = 1
    for t in range(num_tiles_b0):
        var sum_total: Int = 0
        for c in range(num_cores):
            var base = c * TILE_TS_SLOTS_PER_CORE
            var s0 = tile_ts_host[base + t * TILE_TS_STAMPS + 0]
            var s3 = tile_ts_host[base + t * TILE_TS_STAMPS + 3]
            var t_next_entry: UInt64 = s3
            if t + 1 < num_tiles_b0:
                t_next_entry = tile_ts_host[base + (t + 1) * TILE_TS_STAMPS + 0]
            sum_total += Int(t_next_entry - s0)
        var avg_total = sum_total // num_cores
        if avg_total > max_total:
            max_total = avg_total

    # 4-segment diagram: D=DMA wait, S=gi==0 score, P=gi==0 softmax+PV,
    # T=remaining tail (other heads + barrier + next-DMA submit).
    comptime BAR_WIDTH = 70
    for t in range(num_tiles_b0):
        var sum_wait: Int = 0
        var sum_score: Int = 0
        var sum_softpv: Int = 0
        var sum_total: Int = 0
        for c in range(num_cores):
            var base = c * TILE_TS_SLOTS_PER_CORE
            var s0 = tile_ts_host[base + t * TILE_TS_STAMPS + 0]
            var s1 = tile_ts_host[base + t * TILE_TS_STAMPS + 1]
            var s2 = tile_ts_host[base + t * TILE_TS_STAMPS + 2]
            var s3 = tile_ts_host[base + t * TILE_TS_STAMPS + 3]
            sum_wait += Int(s1 - s0)
            sum_score += Int(s2 - s1)
            sum_softpv += Int(s3 - s2)
            var t_next_entry: UInt64 = s3
            if t + 1 < num_tiles_b0:
                t_next_entry = tile_ts_host[base + (t + 1) * TILE_TS_STAMPS + 0]
            sum_total += Int(t_next_entry - s0)
        var avg_wait = sum_wait // num_cores
        var avg_score = sum_score // num_cores
        var avg_softpv = sum_softpv // num_cores
        var avg_total = sum_total // num_cores
        var avg_tail = avg_total - (avg_wait + avg_score + avg_softpv)
        var wait_chars = (avg_wait * BAR_WIDTH) // max_total
        var score_chars = (avg_score * BAR_WIDTH) // max_total
        var softpv_chars = (avg_softpv * BAR_WIDTH) // max_total
        var tail_chars = (avg_tail * BAR_WIDTH) // max_total
        var bar = String("")
        for _ in range(wait_chars):
            bar += "D"
        for _ in range(score_chars):
            bar += "S"
        for _ in range(softpv_chars):
            bar += "P"
        for _ in range(tail_chars):
            bar += "T"
        print("  t", t, " ", bar)

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = kv_blocks_host^
    _ = o_host^
    _ = q_offsets_host^
    _ = cache_lengths_host^
    _ = lut_host^


def main() raises:
    with DeviceContext.qaic() as ctx:
        # Real Gemma-4 decode depth: cache=128 (prefill_len=128, first decode
        # steps). D=256 = sliding-window layers (~50 of 60), D=512 = global
        # layers (~10 of 60). At cache=128 the sliding window (1024) does not
        # clip, so sliding==global here; head config H=32/Hkv=8 gives the
        # production per-core reuse of 2 heads/core.
        var c128: Array[Int, 1] = [128]
        profile_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=8,
            head_dim=256,
            page_size=128,
            batch_size=1,
        ](ctx, c128, UInt32(0xBEEF0128), String("g4 D256 cache=128"))
        var c128b: Array[Int, 1] = [128]
        profile_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=8,
            head_dim=512,
            page_size=128,
            batch_size=1,
        ](ctx, c128b, UInt32(0xBEEF0512), String("g4 D512 cache=128"))
        # Deeper global (D=512) to expose DDR/prefetch behavior as tiles grow.
        var c2k: Array[Int, 1] = [2048]
        profile_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=8,
            head_dim=512,
            page_size=128,
            batch_size=1,
        ](ctx, c2k, UInt32(0xBEEF5122), String("g4 D512 cache=2048"))

        # Production GLOBAL shape (Hkv=4, not the Hkv=8 rows above) at exactly
        # MAX_PROFILED_TILES tiles: this is the row the wall-clock A/B sweep
        # measures, so it is the only one whose (s1 - s0) DMA wait can be
        # compared against a wall-clock delta on the same shape.
        var g4k: Array[Int, 1] = [4096]
        profile_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=4,
            head_dim=512,
            page_size=128,
            batch_size=1,
        ](ctx, g4k, UInt32(0xBEEF4096), String("g4 D512 Hkv=4 cache=4096"))

        # B=1 kv=4096 — single batch with the most tiles (32), so the
        # per-tile DMA-vs-HVX overlap data is densest. Same head config
        # as the Gemma 4 sliding mixed-kv shape (D=256, H=32, Hkv=8).
        var kv1: Array[Int, 1] = [
            4096,
        ]
        profile_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=8,
            head_dim=256,
            page_size=128,
            batch_size=1,
        ](ctx, kv1, UInt32(0xBEEF0006), String("g4 sliding kv=4096"))

        # Original B=4 mixed shape for the per-batch view.
        var kv4: Array[Int, 4] = [1024, 2048, 1536, 4096]
        profile_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=8,
            head_dim=256,
            page_size=128,
            batch_size=4,
        ](ctx, kv4, UInt32(0xBEEF0006), String("g4 sliding mixed B=4"))
