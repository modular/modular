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

# Paired, interleaved A/B for the PREFILL paged-FA path
# (`flash_attention_ragged_paged`), the shape `bench_fa_paged_prod_wall` covers
# but with the coverage that bench is missing:
#
#   * per-device TP=4 SHARD head counts (`H=8 Hkv=4 D=256` sliding,
#     `H=8 Hkv=1 D=512` global), not the whole-model `H=32`. Gemma 4 shards
#     `num_key_value_heads` by `num_devices`, and `total_work = num_q_tiles * H`
#     is what decides how many of the 16 NSPs are busy;
#   * cache depths past 4096, which is where a window bound can act at all;
#   * cache lengths that are NOT multiples of BN=64, so the ragged last tile
#     (the per-key path production hits on nearly every request) is measured;
#   * q_len 5 (spec verify) and 128 (multi-Q-tile pack) alongside q_len 32.
#
# Only the SLIDING shard is here: the module's device-kernel offload budget
# fits about two D>=256 prefill instantiations, and at `local_window == 0` the
# bound is comptime-elided, so a GLOBAL sweep would compile two identical arms
# and control nothing that arm 2 does not already control.
#
# Timing method is `bench_fa_paged_prod_wall`'s and nothing else: a
# `perf_counter_ns` window around `PAIR_OUTER` enqueues, divided by PAIR_OUTER.
# The arms are frozen comptime instantiations in ONE binary so no rebuild
# separates them, the arm order rotates per rep so drift cannot land on one
# arm, and arm 2 is a byte-identical copy of arm 0 carried through the same
# interleave as the noise floor.
#
# Emits `BSAMPLE ... ns=` lines; aggregate offline (median + IQR + paired sign
# test over reps).

from max.gpu.host import Dim
from std.math import sqrt as std_sqrt
from std.time import perf_counter_ns

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention.mha_ragged_paged import (
    flash_attention_ragged_paged,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qaic_max.target import NPU_ALL_THREADS


comptime WARMUP = 5
comptime PAIR_OUTER = 10
comptime PAIR_REPS = 12
comptime BOUND_ARMS = 3

# Cache depths. Powers of two from one window to 32k, plus a non-multiple of
# BN=64 at each scale so the ragged last tile stays on the per-key path.
comptime N_DEPTHS = 12
comptime MAX_KV = 32800


def depth_at(i: Int) -> Int:
    var d: Array[Int, N_DEPTHS] = [
        1024,
        2048,
        4096,
        8192,
        16384,
        32768,
        1000,
        2040,
        4100,
        8200,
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


def fa_prefill_ab_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int = 0,
    sliding_window_tile_bound: Bool = True,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    o: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
):
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    flash_attention_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        sliding_window_tile_bound=sliding_window_tile_bound,
    ](
        q,
        kv_blocks,
        o,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
    )


def sweep_bound_ab[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    batch_size: Int = 1,
    local_window: Int = 0,
    max_q_len: Int = 128,
](ctx: DeviceContext, q_lens: List[Int], seed: UInt32, label: String) raises:
    """Three frozen arms in one binary over a cache-depth sweep.

    arm 0  baseline: walk from tile 0 (`sliding_window_tile_bound=False`)
    arm 1  BOUND: start at the first tile the window can reach
    arm 2  identical to arm 0 -- the NULL CONTROL

    At `local_window == 0` the bound is a comptime no-op, so the whole GLOBAL
    sweep is a second null control.
    """
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    comptime PS = page_size
    comptime num_layers = 1

    var max_pages_per_seq = (MAX_KV + max_q_len + PS - 1) // PS
    var total_blocks = batch_size * max_pages_per_seq

    var q_elems = batch_size * max_q_len * H * D
    var kv_blocks_elems = total_blocks * 2 * num_layers * PS * Hkv * D
    var o_elems = batch_size * max_q_len * H * D

    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_host = List(length=kv_blocks_elems, fill=Float16(0))
    var o_host = List(length=o_elems, fill=Float16(0))
    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_host[i] = Float16((rng.next_unit() - 0.5))
    # Fill one block of random KV then tile it: the full buffer is tens of MiB
    # at 32k and a per-element host RNG loop dominates bench startup. Values
    # only have to be finite and non-degenerate.
    comptime FILL_BLOCK = 65536
    var fill_n = kv_blocks_elems if kv_blocks_elems < FILL_BLOCK else FILL_BLOCK
    for i in range(fill_n):
        kv_host[i] = Float16((rng.next_unit() - 0.5))
    for i in range(fill_n, kv_blocks_elems):
        kv_host[i] = kv_host[i - fill_n]

    var qoff_host = List(length=batch_size + 1, fill=UInt32(0))
    var clen_host = List(length=batch_size, fill=UInt32(0))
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
    ctx.enqueue_copy(kv_dev, kv_host)
    ctx.enqueue_copy(o_dev, o_host)
    ctx.enqueue_copy(qoff_dev, qoff_host)
    ctx.enqueue_copy(lut_dev, lut_host)
    ctx.synchronize()

    comptime k_base = fa_prefill_ab_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=PS,
        local_window=local_window,
        sliding_window_tile_bound=False,
    ]
    comptime k_bound = fa_prefill_ab_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=PS,
        local_window=local_window,
        sliding_window_tile_bound=True,
    ]
    var c_base = ctx.compile_function[k_base]()
    var c_bound = ctx.compile_function[k_bound]()
    # Arm 2 reuses arm 0's compiled function rather than compiling the same
    # comptime kernel twice: the module's device-kernel offload budget is
    # tight, and a second identical compile buys nothing. Arm 2 is still a
    # genuine noise floor -- identical code measured in a different slot of
    # the same rotating interleave.
    var c_null = c_base

    for qi in range(len(q_lens)):
        var q_len = q_lens[qi]
        for b in range(batch_size + 1):
            qoff_host[b] = UInt32(b * q_len)
        ctx.enqueue_copy(qoff_dev, qoff_host)
        for di in range(N_DEPTHS):
            var kv = depth_at(di)
            for b in range(batch_size):
                clen_host[b] = UInt32(kv)
            ctx.enqueue_copy(clen_dev, clen_host)
            ctx.synchronize()

            for _ in range(WARMUP):
                for k in range(BOUND_ARMS):
                    if k == 0:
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
                    elif k == 1:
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
                    else:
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
                        else:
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
                    ctx.synchronize()
                    var ns = Int(perf_counter_ns() - t0) // PAIR_OUTER
                    print(
                        "BSAMPLE",
                        label,
                        "D=",
                        D,
                        "q=",
                        q_len,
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
    _ = kv_host^
    _ = o_host^
    _ = qoff_host^
    _ = clen_host^
    _ = lut_host^


def main() raises:
    print("== bench_fa_prefill_ab_sweep: paged FA prefill, kv sweep ==")
    print("   PAIR_OUTER=", PAIR_OUTER, " PAIR_REPS=", PAIR_REPS)
    print("   WARMUP=", WARMUP, " MAX_KV=", MAX_KV)

    with DeviceContext.qaic() as ctx:
        # q_len does not enter the kernel instantiation, so one compiled arm
        # pair covers all three: q=5 spec verify, q=32 chunked prefill,
        # q=128 the multi-Q-tile pack.
        var q_lens = List[Int]()
        q_lens.append(5)
        q_lens.append(32)
        q_lens.append(128)

        # SLIDING per-device shard (H=8 Hkv=4 D=256, window 1024) -- the shape
        # the bound acts on.
        sweep_bound_ab[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            batch_size=1,
            local_window=1024,
        ](ctx, q_lens, UInt32(0xFB00C001), String("pf_sliding_sw1024"))
