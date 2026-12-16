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

# Paired A/B kv-depth sweep for the paged HVX decode kernel.
#
# Exists because `bench_fa_decode_hvx_ragged_paged.mojo` cannot answer "at what
# depth does a compute-side change stop paying": its deepest GLOBAL D=512 row is
# kv=2048, every kv it uses is a multiple of 128 (so the per-key tail-tile path
# at `fa_decode_hvx_ragged_paged.mojo:628` never runs), and half its wall clock
# goes to the HMX comparison arm this sweep does not need.
#
# `kv_len` is a runtime value, so one compiled kernel serves every depth here:
# buffers are allocated once at MAX_KV and only `cache_lengths` changes between
# depths. The intended use is to build two binaries (baseline and modified) and
# alternate whole runs of each, taking the median over runs.
#
# Target family: dragonfly (Hexagon v68 HVX, 128B mode).

from max.gpu.host import Dim
from std.math import ceildiv, sqrt as std_sqrt
from std.time import perf_counter_ns

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention.fa_decode_hvx_ragged_paged import (
    fa_decode_hvx_ragged_paged,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qaic_max.target import NPU_ALL_THREADS


comptime OUTER = 50
comptime WARMUP = 5
comptime MAX_KV = 8192

# Paired A/B: launches per timed sample, and rounds of the 4-arm rotation.
comptime PAIR_OUTER = 10
comptime PAIR_REPS = 12
comptime PAIR_ARMS = 5

# Deep depths, run from their own (much larger) buffers. The KV footprint is
# `ceildiv(max_kv, 128) * 2 * page_size * Hkv * D * 2 B` per batch, i.e. 67 MB
# per batch at GLOBAL D=512 and 135 MB at SLIDING D=256 with `max_kv = 32800`
# -- so these get a separate sweep rather than inflating the shallow one.
comptime MAX_KV_DEEP = 32800
comptime N_DEEP_DEPTHS = 4


def deep_depth_at(i: Int) -> Int:
    var d: Array[Int, N_DEEP_DEPTHS] = [
        16384,
        16400,
        32768,
        32800,
    ]
    return d[i]


# Aligned depths, then depths that are NOT multiples of the BN=128 tile: those
# force the ragged last tile onto the per-key reference path, which production
# hits on nearly every request and which no other bench covers.
comptime N_DEPTHS = 12


def depth_at(i: Int) -> Int:
    var d: Array[Int, N_DEPTHS] = [
        512,
        2048,
        4096,
        8192,
        520,
        1000,
        2040,
        4100,
        # Shallow depths: the decode regime a short prompt runs at, and the one
        # where a fixed per-call cost is a large share of the launch. 128 is one
        # full tile (so a two-core split has nothing to split), 256 is two.
        128,
        136,
        256,
        264,
    ]
    return d[i]


# Window-bound sweep depths: powers of two from one window (1024) to 32k, so
# the curve shows whether SLIDING wall clock goes flat in kv, plus a
# non-multiple-of-128 point at each scale to keep the ragged last tile on the
# per-key reference path.
comptime MAX_KV_BOUND = 32800
comptime N_BOUND_DEPTHS = 11
comptime BOUND_ARMS = 4


def bound_depth_at(i: Int) -> Int:
    var d: Array[Int, N_BOUND_DEPTHS] = [
        1024,
        2048,
        4096,
        8192,
        16384,
        32768,
        1000,
        2040,
        4100,
        16400,
        32800,
    ]
    return d[i]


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


def fa_paged_decode_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int = 0,
    pairwise_kv_split: Bool = True,
    pair_async_ack: Bool = True,
    kv_slice_across_heads: Bool = False,
    sliding_window_tile_bound: Bool = True,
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
):
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    fa_decode_hvx_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        pairwise_kv_split=pairwise_kv_split,
        pair_async_ack=pair_async_ack,
        kv_slice_across_heads=kv_slice_across_heads,
        sliding_window_tile_bound=sliding_window_tile_bound,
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
    )


def sweep_shape[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    batch_size: Int,
    local_window: Int = 0,
](ctx: DeviceContext, seed: UInt32, label: String) raises:
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    var num_layers = 1
    var max_pages_per_seq = ceildiv(MAX_KV, page_size)
    var num_blocks = max_pages_per_seq * batch_size

    var q_elems = batch_size * H * D
    var kv_blocks_elems = num_blocks * 2 * num_layers * page_size * Hkv * D
    var o_elems = batch_size * H * D

    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_blocks_host = List(length=kv_blocks_elems, fill=Float16(0))
    var o_host = List(length=o_elems, fill=Float16(0))
    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_host[i] = Float16((rng.next_unit() - 0.5))
    for i in range(kv_blocks_elems):
        kv_blocks_host[i] = Float16((rng.next_unit() - 0.5))

    var q_offsets_host = List(
        length=batch_size + 1, fill_with=lambda (b: Int) -> UInt32: UInt32(b)
    )
    var cache_lengths_host = List(length=batch_size, fill=UInt32(0))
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
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_dev, kv_blocks_host)
    ctx.enqueue_copy(o_dev, o_host)
    ctx.enqueue_copy(qoff_dev, q_offsets_host)
    ctx.enqueue_copy(lut_dev, lut_host)
    ctx.synchronize()

    comptime fa_fn = fa_paged_decode_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        local_window=local_window,
    ]
    var fa_compiled = ctx.compile_function[fa_fn]()

    for di in range(N_DEPTHS):
        var kv = depth_at(di)
        # q_len is 1, so cache_length is kv - 1.
        for b in range(batch_size):
            cache_lengths_host[b] = UInt32(kv - 1)
        ctx.enqueue_copy(clen_dev, cache_lengths_host)
        ctx.synchronize()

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
                grid_dim=Dim(num_cores),
                block_dim=Dim(NPU_ALL_THREADS),
            )
        ctx.synchronize()
        var fa_ns = Int(perf_counter_ns() - t0) // OUTER
        # One machine-readable row per (shape, kv) for the paired A/B reducer.
        print("ROW", label, "D=", D, "B=", batch_size, "kv=", kv, "ns=", fa_ns)

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = kv_blocks_host^
    _ = o_host^
    _ = q_offsets_host^
    _ = cache_lengths_host^
    _ = lut_host^


def sweep_pair_ab[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    batch_size: Int,
    local_window: Int = 0,
    deep: Bool = False,
](ctx: DeviceContext, seed: UInt32, label: String) raises:
    """Paired, interleaved A/B of the pairwise kv split at one shape.

    Five arms live in ONE binary, so no rebuild ever separates them:
      arm 0  baseline: one core per head, half the device idle
      arm 1  PAIRWISE split, async ack (two cores per head, half the tiles)
      arm 2  ACROSS-HEADS kv slice (every core a distinct slice, all heads,
             reduced over the cores by a binary tree)
      arm 3  identical to arm 0 -- the NULL CONTROL. Any arm-0-vs-arm-3 gap is
             pure measurement noise at that (shape, kv), and a real effect has
             to clear it.
      arm 4  PAIRWISE split, BLOCKING ack -- isolates what making the exchange
             async is worth (arm 1 vs arm 4).

    Arm order rotates every rep so each arm spends equal time in every slot of
    the round, which is what stops a monotone drift (DVFS, thermals, a
    neighbour on the box) from loading onto one arm. Samples are printed raw;
    median / IQR / sign test are reduced offline.

    `deep` switches to the 16k/32k depth table and its much larger buffers.
    """
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    comptime MK = MAX_KV_DEEP if deep else MAX_KV
    comptime ND = N_DEEP_DEPTHS if deep else N_DEPTHS
    var num_layers = 1
    var max_pages_per_seq = ceildiv(MK, page_size)
    var num_blocks = max_pages_per_seq * batch_size

    var q_elems = batch_size * H * D
    var kv_blocks_elems = num_blocks * 2 * num_layers * page_size * Hkv * D
    var o_elems = batch_size * H * D

    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_blocks_host = List(length=kv_blocks_elems, fill=Float16(0))
    var o_host = List(length=o_elems, fill=Float16(0))
    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_host[i] = Float16((rng.next_unit() - 0.5))
    # The deep shapes are up to 539M elements; a per-element RNG there costs
    # minutes of pure fill. Draw one page-sized block and tile it instead --
    # the timing is data-independent (every vector op here is fixed-latency and
    # every loop trip count comes from kv, not from the values), while every
    # PHYSICAL page stays distinct, which is the part that matters: a smaller
    # unique DDR footprint measurably changes this kernel's transfer cost.
    comptime FILL_BLOCK = 65536
    var fill_n = kv_blocks_elems if kv_blocks_elems < FILL_BLOCK else FILL_BLOCK
    for i in range(fill_n):
        kv_blocks_host[i] = Float16((rng.next_unit() - 0.5))
    for i in range(fill_n, kv_blocks_elems):
        kv_blocks_host[i] = kv_blocks_host[i - fill_n]

    var q_offsets_host = List(
        length=batch_size + 1, fill_with=lambda (b: Int) -> UInt32: UInt32(b)
    )
    var cache_lengths_host = List(length=batch_size, fill=UInt32(0))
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
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_dev, kv_blocks_host)
    ctx.enqueue_copy(o_dev, o_host)
    ctx.enqueue_copy(qoff_dev, q_offsets_host)
    ctx.enqueue_copy(lut_dev, lut_host)
    ctx.synchronize()

    comptime fn_off = fa_paged_decode_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        local_window=local_window,
        pairwise_kv_split=False,
    ]
    comptime fn_blk = fa_paged_decode_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        local_window=local_window,
        pairwise_kv_split=True,
        pair_async_ack=False,
    ]
    comptime fn_asy = fa_paged_decode_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        local_window=local_window,
        pairwise_kv_split=True,
        pair_async_ack=True,
    ]
    comptime fn_slc = fa_paged_decode_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        local_window=local_window,
        pairwise_kv_split=False,
        kv_slice_across_heads=True,
    ]
    var c_off = ctx.compile_function[fn_off]()
    var c_asy = ctx.compile_function[fn_asy]()
    var c_slc = ctx.compile_function[fn_slc]()
    var c_null = ctx.compile_function[fn_off]()
    var c_blk = ctx.compile_function[fn_blk]()

    for di in range(ND):
        var kv = deep_depth_at(di) if deep else depth_at(di)
        for b in range(batch_size):
            cache_lengths_host[b] = UInt32(kv - 1)
        ctx.enqueue_copy(clen_dev, cache_lengths_host)
        ctx.synchronize()

        for arm in range(PAIR_ARMS):
            for _ in range(WARMUP):
                if arm == 0:
                    ctx.enqueue_function(
                        c_off,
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
                        grid_dim=Dim(num_cores),
                        block_dim=Dim(NPU_ALL_THREADS),
                    )
                elif arm == 1:
                    ctx.enqueue_function(
                        c_asy,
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
                        grid_dim=Dim(num_cores),
                        block_dim=Dim(NPU_ALL_THREADS),
                    )
                elif arm == 2:
                    ctx.enqueue_function(
                        c_slc,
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
                        grid_dim=Dim(num_cores),
                        block_dim=Dim(NPU_ALL_THREADS),
                    )
                elif arm == 3:
                    ctx.enqueue_function(
                        c_null,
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
                        grid_dim=Dim(num_cores),
                        block_dim=Dim(NPU_ALL_THREADS),
                    )
                else:
                    ctx.enqueue_function(
                        c_blk,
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
                        grid_dim=Dim(num_cores),
                        block_dim=Dim(NPU_ALL_THREADS),
                    )
            ctx.synchronize()

        for rep in range(PAIR_REPS):
            for k in range(PAIR_ARMS):
                var arm = (rep + k) % PAIR_ARMS
                var t0 = perf_counter_ns()
                for _ in range(PAIR_OUTER):
                    if arm == 0:
                        ctx.enqueue_function(
                            c_off,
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
                            grid_dim=Dim(num_cores),
                            block_dim=Dim(NPU_ALL_THREADS),
                        )
                    elif arm == 1:
                        ctx.enqueue_function(
                            c_asy,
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
                            grid_dim=Dim(num_cores),
                            block_dim=Dim(NPU_ALL_THREADS),
                        )
                    elif arm == 2:
                        ctx.enqueue_function(
                            c_slc,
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
                            grid_dim=Dim(num_cores),
                            block_dim=Dim(NPU_ALL_THREADS),
                        )
                    elif arm == 3:
                        ctx.enqueue_function(
                            c_null,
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
                            grid_dim=Dim(num_cores),
                            block_dim=Dim(NPU_ALL_THREADS),
                        )
                    else:
                        ctx.enqueue_function(
                            c_blk,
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
                            grid_dim=Dim(num_cores),
                            block_dim=Dim(NPU_ALL_THREADS),
                        )
                ctx.synchronize()
                var ns = Int(perf_counter_ns() - t0) // PAIR_OUTER
                print(
                    "SAMPLE",
                    label,
                    "D=",
                    D,
                    "B=",
                    batch_size,
                    "kv=",
                    kv,
                    "arm=",
                    arm,
                    "rep=",
                    rep,
                    "ns=",
                    ns,
                )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = kv_blocks_host^
    _ = o_host^
    _ = q_offsets_host^
    _ = cache_lengths_host^
    _ = lut_host^


def sweep_bound_ab[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    batch_size: Int,
    local_window: Int = 0,
    max_kv: Int = MAX_KV_BOUND,
    n_depths: Int = N_BOUND_DEPTHS,
](ctx: DeviceContext, seed: UInt32, label: String) raises:
    """Paired, interleaved A/B of the sliding-window tile-range bound.

    Four arms in ONE binary, so no rebuild separates them:
      arm 0  baseline: walk the whole cache (`sliding_window_tile_bound=False`)
      arm 1  BOUND: start the walk at the first tile inside the window
      arm 2  identical to arm 0 -- the NULL CONTROL
      arm 3  BOUND with both kv splits off: the bound on its own, one core per
             head, which is what shows whether the curve goes flat in kv

    Arms 0-2 carry the production split configuration (across-heads at GLOBAL,
    pairwise at SLIDING). At `local_window == 0` the bound is a comptime no-op,
    so the whole GLOBAL sweep is a second null control.
    """
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    var num_layers = 1
    var max_pages_per_seq = ceildiv(max_kv, page_size)
    var num_blocks = max_pages_per_seq * batch_size

    var q_elems = batch_size * H * D
    var kv_blocks_elems = num_blocks * 2 * num_layers * page_size * Hkv * D
    var o_elems = batch_size * H * D

    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_blocks_host = List(length=kv_blocks_elems, fill=Float16(0))
    var o_host = List(length=o_elems, fill=Float16(0))
    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_host[i] = Float16((rng.next_unit() - 0.5))
    comptime FILL_BLOCK = 65536
    var fill_n = kv_blocks_elems if kv_blocks_elems < FILL_BLOCK else FILL_BLOCK
    for i in range(fill_n):
        kv_blocks_host[i] = Float16((rng.next_unit() - 0.5))
    for i in range(fill_n, kv_blocks_elems):
        kv_blocks_host[i] = kv_blocks_host[i - fill_n]

    var q_offsets_host = List(
        length=batch_size + 1, fill_with=lambda (b: Int) -> UInt32: UInt32(b)
    )
    var cache_lengths_host = List(length=batch_size, fill=UInt32(0))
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
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_dev, kv_blocks_host)
    ctx.enqueue_copy(o_dev, o_host)
    ctx.enqueue_copy(qoff_dev, q_offsets_host)
    ctx.enqueue_copy(lut_dev, lut_host)
    ctx.synchronize()

    comptime fn_base = fa_paged_decode_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        local_window=local_window,
        pairwise_kv_split=True,
        kv_slice_across_heads=True,
        sliding_window_tile_bound=False,
    ]
    comptime fn_bound = fa_paged_decode_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        local_window=local_window,
        pairwise_kv_split=True,
        kv_slice_across_heads=True,
        sliding_window_tile_bound=True,
    ]
    comptime fn_bound_nosplit = fa_paged_decode_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        local_window=local_window,
        pairwise_kv_split=False,
        kv_slice_across_heads=False,
        sliding_window_tile_bound=True,
    ]
    var c_base = ctx.compile_function[fn_base]()
    var c_bound = ctx.compile_function[fn_bound]()
    var c_null = ctx.compile_function[fn_base]()
    var c_nosplit = ctx.compile_function[fn_bound_nosplit]()

    for di in range(n_depths):
        var kv = bound_depth_at(di)
        for b in range(batch_size):
            cache_lengths_host[b] = UInt32(kv - 1)
        ctx.enqueue_copy(clen_dev, cache_lengths_host)
        ctx.synchronize()

        for arm in range(BOUND_ARMS):
            for _ in range(WARMUP):
                if arm == 0:
                    ctx.enqueue_function(
                        c_base,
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
                        grid_dim=Dim(num_cores),
                        block_dim=Dim(NPU_ALL_THREADS),
                    )
                elif arm == 1:
                    ctx.enqueue_function(
                        c_bound,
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
                        grid_dim=Dim(num_cores),
                        block_dim=Dim(NPU_ALL_THREADS),
                    )
                elif arm == 2:
                    ctx.enqueue_function(
                        c_null,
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
                        grid_dim=Dim(num_cores),
                        block_dim=Dim(NPU_ALL_THREADS),
                    )
                else:
                    ctx.enqueue_function(
                        c_nosplit,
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
                        grid_dim=Dim(num_cores),
                        block_dim=Dim(NPU_ALL_THREADS),
                    )
            ctx.synchronize()

        for rep in range(PAIR_REPS):
            for k in range(BOUND_ARMS):
                var arm = (rep + k) % BOUND_ARMS
                var t0 = perf_counter_ns()
                for _ in range(PAIR_OUTER):
                    if arm == 0:
                        ctx.enqueue_function(
                            c_base,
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
                            grid_dim=Dim(num_cores),
                            block_dim=Dim(NPU_ALL_THREADS),
                        )
                    elif arm == 1:
                        ctx.enqueue_function(
                            c_bound,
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
                            grid_dim=Dim(num_cores),
                            block_dim=Dim(NPU_ALL_THREADS),
                        )
                    elif arm == 2:
                        ctx.enqueue_function(
                            c_null,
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
                            grid_dim=Dim(num_cores),
                            block_dim=Dim(NPU_ALL_THREADS),
                        )
                    else:
                        ctx.enqueue_function(
                            c_nosplit,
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
                            grid_dim=Dim(num_cores),
                            block_dim=Dim(NPU_ALL_THREADS),
                        )
                ctx.synchronize()
                var ns = Int(perf_counter_ns() - t0) // PAIR_OUTER
                print(
                    "BSAMPLE",
                    label,
                    "D=",
                    D,
                    "B=",
                    batch_size,
                    "kv=",
                    kv,
                    "arm=",
                    arm,
                    "rep=",
                    rep,
                    "ns=",
                    ns,
                )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = kv_blocks_host^
    _ = o_host^
    _ = q_offsets_host^
    _ = cache_lengths_host^
    _ = lut_host^


def main() raises:
    print("== bench_fa_decode_ab_sweep: paged HVX decode, kv sweep ==")
    print("   OUTER=", OUTER, " WARMUP=", WARMUP, " MAX_KV=", MAX_KV)
    print("   PAIR_OUTER=", PAIR_OUTER, " PAIR_REPS=", PAIR_REPS)

    with DeviceContext.qaic() as ctx:
        # ---- Sliding-window tile-range bound. SLIDING first: it is the shape
        # the bound acts on, and the kv curve there is the whole claim. GLOBAL
        # follows as a null control (`local_window == 0` folds the bound away
        # at compile time, so any arm-0-vs-arm-1 gap there is noise).
        sweep_bound_ab[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            batch_size=1,
            local_window=1024,
        ](ctx, UInt32(0xAB00C001), String("bound_sliding_sw1024"))

        sweep_bound_ab[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            batch_size=8,
            local_window=1024,
        ](ctx, UInt32(0xAB00C002), String("bound_sliding_sw1024"))

        sweep_bound_ab[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=1,
        ](ctx, UInt32(0xAB00C003), String("bound_global"))

        sweep_bound_ab[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=8,
        ](ctx, UInt32(0xAB00C004), String("bound_global"))

        # Per-device TP=4 SHARD shapes: the only shapes where the pairwise kv
        # split engages (`2 * n_heads <= num_cores`), and the shapes serving
        # actually launches. GLOBAL is `H=8 Hkv=1 D=512`, SLIDING
        # `H=8 Hkv=4 D=256`.
        sweep_pair_ab[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=1,
        ](ctx, UInt32(0xAB00A001), String("shard_global"))

        sweep_pair_ab[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=8,
        ](ctx, UInt32(0xAB00A002), String("shard_global"))

        sweep_pair_ab[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            batch_size=1,
            local_window=1024,
        ](ctx, UInt32(0xAB00A003), String("shard_sliding_sw1024"))

        sweep_pair_ab[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            batch_size=8,
            local_window=1024,
        ](ctx, UInt32(0xAB00A004), String("shard_sliding_sw1024"))

        # Deep depths (16k / 32k, plus a non-multiple-of-128 point at each).
        # Separate calls because the buffers are 8x larger.
        sweep_pair_ab[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=1,
            deep=True,
        ](ctx, UInt32(0xAB00B001), String("deep_shard_global"))

        sweep_pair_ab[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=8,
            deep=True,
        ](ctx, UInt32(0xAB00B002), String("deep_shard_global"))

        sweep_pair_ab[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            batch_size=1,
            local_window=1024,
            deep=True,
        ](ctx, UInt32(0xAB00B003), String("deep_shard_sliding_sw1024"))

        sweep_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=4,
            head_dim=512,
            page_size=128,
            batch_size=1,
        ](ctx, UInt32(0xAB000001), String("global"))

        sweep_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=4,
            head_dim=512,
            page_size=128,
            batch_size=2,
        ](ctx, UInt32(0xAB000002), String("global"))

        sweep_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=16,
            head_dim=256,
            page_size=128,
            batch_size=1,
            local_window=1024,
        ](ctx, UInt32(0xAB000003), String("sliding_sw1024"))

        sweep_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=16,
            head_dim=256,
            page_size=128,
            batch_size=2,
            local_window=1024,
        ](ctx, UInt32(0xAB000004), String("sliding_sw1024"))
