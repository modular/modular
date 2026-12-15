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

# Profile bench for the HMX prefill body. Runs flash_attention with
# instrumented=True; the body stamps PCYCLE values into a DDR buffer at
# slot boundaries that line up with the body's sync points (see the
# tile_ts_buf comment in _mha_per_tile.mojo for the per-slot meaning).
#
# Setup: H=Hkv=1, num_cores=1, q_len=BM=32 — one NSP processes one head's
# one Q-tile, so the buffer is a clean per-kvi timeline. Bulk path
# (kv_pre_converted=True) is used when bulk fits VTCM; the tile path
# (D=512 kv>=3328 here) lights up the DMA-wait and crouton-convert slots
# which are sentinel in the bulk case.

from max.gpu.host import Dim
from qaic_max import DeviceContext  # extend DeviceContext
from std.math import ceildiv, sqrt as std_sqrt
from std.time import perf_counter_ns

from builtin_kernels.qaic.attention.mha import fa_kv_tile_rows, flash_attention
from qaic_max.target import NPU_ALL_THREADS


comptime OUTER = 30
comptime WARMUP = 5
comptime BM_HMX = 32  # _fa_per_tile_body's Q-tile rows (constant in production)
# _fa_per_tile_body's KV-tile rows come from `fa_kv_tile_rows` (mha.mojo):
# head_dim, or fewer where that layout does not fit VTCM. BN is NOT a fixed
# constant; compute it per shape.
comptime TILE_STAMP_SLOTS = 16
# Bound: with the smallest supported head_dim=64 and largest kv_len=8192,
# num_kv_tiles = ceildiv(8192, 64) = 128.
comptime MAX_PROFILED_KVI = 128
comptime _TS_SENTINEL: UInt64 = 0xFEEDFACE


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


def fa_prefill_hmx_profile_kernel[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    seq_len: Int,
    local_window: Int = 0,
    n_q_tile: Int = 1,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    k: Pointer[Float16, MutUnsafeAnyOrigin],
    v: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_len: Int,
    kv_len: Int,
    current_t: Int,
    tile_ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin],
):
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    flash_attention[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        seq_len=seq_len,
        n_kv_heads=n_heads,
        local_window=local_window,
        instrumented=True,
        n_q_tile=n_q_tile,
    ](
        q,
        k,
        v,
        output,
        q_len,
        kv_len,
        current_t,
        scale,
        tile_ts_buf,
    )


def profile_shape[
    head_dim: Int,
    local_window: Int = 0,
    n_q_tile: Int = 1,
](
    ctx: DeviceContext,
    kv_len: Int,
    seed: UInt32,
    label: String,
    q_len_override: Int = -1,
) raises:
    comptime D = head_dim
    # _fa_per_tile_body iterates with `fa_kv_tile_rows` rows. The kernel
    # stamps into slot base=kvi*TILE_STAMP_SLOTS for kvi in
    # [0, ceildiv(kv_len, BN)); any slot past that is a sentinel.
    comptime BN = fa_kv_tile_rows[DType.float16, head_dim, n_q_tile]()
    comptime num_cores = 1
    comptime H = 1
    # Default q_len = BM (one Q-tile per call). Pass q_len_override to force
    # multiple Q-tiles per call so the tile-path multi-Q dispatch actually
    # packs (n_q_tile sweep is only meaningful with q_len >= n_q_tile * BM).
    var q_len = BM_HMX if q_len_override < 0 else q_len_override
    # seq_len affects nothing perf-relevant downstream but is required
    # for flash_attention's signature; pass kv_len.
    comptime SEQ_LEN = 8192

    var q_elems = q_len * H * D
    var k_elems = kv_len * H * D
    var v_elems = kv_len * H * D
    var o_elems = q_len * H * D
    var tile_ts_elems = MAX_PROFILED_KVI * TILE_STAMP_SLOTS

    var q_host = List(length=q_elems, fill=Float16(0))
    var k_host = List(length=k_elems, fill=Float16(0))
    var v_host = List(length=v_elems, fill=Float16(0))
    var o_host = List(length=o_elems, fill=Float16(0))
    var tile_ts_host = List(length=tile_ts_elems, fill=_TS_SENTINEL)

    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_host[i] = Float16((rng.next_unit() - 0.5))
    for i in range(k_elems):
        k_host[i] = Float16((rng.next_unit() - 0.5))
    for i in range(v_elems):
        v_host[i] = Float16((rng.next_unit() - 0.5))

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var k_dev = ctx.enqueue_create_buffer[.float16](k_elems)
    var v_dev = ctx.enqueue_create_buffer[.float16](v_elems)
    var o_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    var tile_ts_dev = ctx.enqueue_create_buffer[.uint64](tile_ts_elems)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(k_dev, k_host)
    ctx.enqueue_copy(v_dev, v_host)
    ctx.enqueue_copy(o_dev, o_host)
    ctx.enqueue_copy(tile_ts_dev, tile_ts_host)
    ctx.synchronize()

    comptime fa_fn = fa_prefill_hmx_profile_kernel[
        num_cores=num_cores,
        n_heads=H,
        head_dim=D,
        seq_len=SEQ_LEN,
        local_window=local_window,
        n_q_tile=n_q_tile,
    ]
    var fa_compiled = ctx.compile_function[fa_fn]()

    # Set current_t so that all kv tiles fall in the un-masked region under
    # causal attention. With q_len=BM=32, the Q rows occupy positions
    # current_t..current_t+31. For all KV tiles up to kv_len-1 to be in
    # range, set current_t = kv_len - q_len so Q sits at the cache tail.
    var current_t = kv_len - q_len
    if current_t < 0:
        current_t = 0
    for _ in range(WARMUP):
        ctx.enqueue_function(
            fa_compiled,
            q_dev,
            k_dev,
            v_dev,
            o_dev,
            q_len,
            kv_len,
            current_t,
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
            k_dev,
            v_dev,
            o_dev,
            q_len,
            kv_len,
            current_t,
            tile_ts_dev,
            grid_dim=Dim(num_cores),
            block_dim=Dim(NPU_ALL_THREADS),
        )
    ctx.synchronize()
    var fa_ns = Int(perf_counter_ns() - t0) // OUTER

    ctx.enqueue_copy(tile_ts_host, tile_ts_dev)
    ctx.synchronize()

    var num_kv_tiles = ceildiv(kv_len, BN)
    if num_kv_tiles > MAX_PROFILED_KVI:
        num_kv_tiles = MAX_PROFILED_KVI

    print()
    print(
        "==",
        label,
        " D=",
        D,
        " q_len=",
        q_len,
        " kv_len=",
        kv_len,
        " num_kv_tiles=",
        num_kv_tiles,
        " local_window=",
        local_window,
        " n_q_tile=",
        n_q_tile,
        "==",
    )
    print("    avg wall-clock per call =", fa_ns, "ns")
    print()
    print(
        "   kvi |dma_wait|kv_conv |qk_phase|  mask  | update |smax_hvx|pv_wait"
        " |smax+pv | hmx_pv |  oacc  | total"
    )
    print(
        "  -----+--------+--------+--------+--------+--------+--------+--------+--------+--------+--------+------"
    )

    # Sums for averaging.
    var sum_dma: Int = 0
    var sum_kvconv: Int = 0
    var sum_qk: Int = 0
    var sum_mask: Int = 0
    var sum_update: Int = 0
    var sum_smax_hvx: Int = 0
    var sum_pv_wait: Int = 0
    var sum_smaxpv: Int = 0
    var sum_oacc: Int = 0
    var sum_total: Int = 0
    var sum_hmx_pv: Int = 0
    var sum_hmx_pv_n: Int = 0
    var sum_n: Int = 0
    var has_tile_stamps = False
    # update_and_write_p per-row sub-phase sums (T0's first-row samples).
    var sum_uw_p1: Int = 0
    var sum_uw_rs: Int = 0
    var sum_uw_p2: Int = 0
    var sum_uw_st: Int = 0
    var sum_uw_row: Int = 0
    var sum_uw_n: Int = 0

    for kvi in range(num_kv_tiles):
        var base = kvi * TILE_STAMP_SLOTS
        var t0_v = tile_ts_host[base + 0]
        var t1_v = tile_ts_host[
            base + 1
        ]  # after DMA wait sync (tile path only)
        var t2_v = tile_ts_host[
            base + 2
        ]  # after K/V crouton convert (tile path)
        var t3_v = tile_ts_host[base + 3]
        var t4_v = tile_ts_host[base + 4]
        var t5_v = tile_ts_host[base + 5]
        var t6_v = tile_ts_host[base + 6]  # HVX-T0 softmax-done (no sync)
        var t7_v = tile_ts_host[
            base + 7
        ]  # HVX-T0 mask-done (before update_and_write_p)
        var t8_v = tile_ts_host[base + 8]  # T4 before HMX PV issue
        var t9_v = tile_ts_host[base + 9]  # T4 after HMX PV issue done
        # update_and_write_p sub-phase stamps (T0, first row only):
        # slot 10 = entry, 11 = after pass1 (load+scale+max-scan+reduce),
        # 12 = after lazy-rescale, 13 = after pass2 (exp+store+sum),
        # 14 = exit (after state store).
        var t10_v = tile_ts_host[base + 10]
        var t11_v = tile_ts_host[base + 11]
        var t12_v = tile_ts_host[base + 12]
        var t13_v = tile_ts_host[base + 13]
        var t14_v = tile_ts_host[base + 14]

        if t0_v == _TS_SENTINEL or t5_v == _TS_SENTINEL:
            print("   [", kvi, "] (slots missing - kernel didn't reach)")
            continue

        var dma_d: Int = 0
        var kvconv_d: Int = 0
        var qk_d: Int
        if t1_v != _TS_SENTINEL and t2_v != _TS_SENTINEL:
            # Tile path — DMA + crouton convert + Q·K^T are serial per kvi.
            dma_d = Int(t1_v - t0_v)
            kvconv_d = Int(t2_v - t1_v)
            qk_d = Int(t3_v - t2_v)
            has_tile_stamps = True
        else:
            # Bulk path — no DMA + no crouton convert; qk slot is HVX O_acc
            # update + HMX Q·K^T overlap.
            qk_d = Int(t3_v - t0_v)
        var smaxpv_d = Int(t4_v - t3_v)
        var smax_hvx_d = Int(t6_v - t3_v)
        var pv_wait_d = Int(t4_v - t6_v)
        var oacc_d = Int(t5_v - t4_v)
        var total = Int(t5_v - t0_v)

        # mask = (t7 - t3), update = (t6 - t7). Slot 7 may be sentinel if
        # the kernel didn't instrument it (older build); fall back to -1.
        var mask_d: Int = -1
        var update_d: Int = -1
        if t7_v != _TS_SENTINEL:
            mask_d = Int(t7_v - t3_v)
            update_d = Int(t6_v - t7_v)
        # HMX PV issue duration = t9 - t8 (T4 PCYCLE). Both sentinel for
        # kvi=0 (no PV in first iter) and for the bulk-path's first kvi.
        var hmx_pv_d: Int = -1
        if t8_v != _TS_SENTINEL and t9_v != _TS_SENTINEL:
            hmx_pv_d = Int(t9_v - t8_v)
        # update_and_write_p per-row sub-phase deltas (row 0 only, T0).
        var uw_p1_d: Int = -1  # pass1: load + scale + max-scan + reduce
        var uw_rs_d: Int = -1  # lazy-rescale (or full merge)
        var uw_p2_d: Int = -1  # pass2: exp + store P + row_p_sum
        var uw_st_d: Int = -1  # state store (l update)
        var uw_row_d: Int = -1  # full one-row update_and_write_p
        if (
            t10_v != _TS_SENTINEL
            and t11_v != _TS_SENTINEL
            and t12_v != _TS_SENTINEL
            and t13_v != _TS_SENTINEL
            and t14_v != _TS_SENTINEL
        ):
            uw_p1_d = Int(t11_v - t10_v)
            uw_rs_d = Int(t12_v - t11_v)
            uw_p2_d = Int(t13_v - t12_v)
            uw_st_d = Int(t14_v - t13_v)
            uw_row_d = Int(t14_v - t10_v)

        sum_dma += dma_d
        sum_kvconv += kvconv_d
        sum_qk += qk_d
        if mask_d >= 0:
            sum_mask += mask_d
            sum_update += update_d
        if hmx_pv_d >= 0:
            sum_hmx_pv += hmx_pv_d
            sum_hmx_pv_n += 1
        sum_smax_hvx += smax_hvx_d
        sum_pv_wait += pv_wait_d
        sum_smaxpv += smaxpv_d
        sum_oacc += oacc_d
        sum_total += total
        sum_n += 1
        if uw_p1_d >= 0:
            sum_uw_p1 += uw_p1_d
            sum_uw_rs += uw_rs_d
            sum_uw_p2 += uw_p2_d
            sum_uw_st += uw_st_d
            sum_uw_row += uw_row_d
            sum_uw_n += 1

        print(
            "  ",
            kvi,
            " |",
            dma_d,
            "|",
            kvconv_d,
            "|",
            qk_d,
            "|",
            mask_d,
            "|",
            update_d,
            "|",
            smax_hvx_d,
            "|",
            pv_wait_d,
            "|",
            smaxpv_d,
            "|",
            hmx_pv_d,
            "|",
            oacc_d,
            "|",
            total,
        )

    if sum_n > 0:
        print()
        var avg_mask: Int = -1
        var avg_update: Int = -1
        if sum_mask > 0 or sum_update > 0:
            avg_mask = sum_mask // sum_n
            avg_update = sum_update // sum_n
        var avg_hmx_pv: Int = -1
        if sum_hmx_pv_n > 0:
            avg_hmx_pv = sum_hmx_pv // sum_hmx_pv_n
        # update_and_write_p per-row averages (row 0 sample). Multiply by
        # rows_per_thread=BM/num_softmax_threads=8 to compare to `update`.
        if sum_uw_n > 0:
            print(
                "  update_and_write_p sub-phase per-row (T0 row 0, n=",
                sum_uw_n,
                "): pass1=",
                sum_uw_p1 // sum_uw_n,
                " rescale=",
                sum_uw_rs // sum_uw_n,
                " pass2=",
                sum_uw_p2 // sum_uw_n,
                " state=",
                sum_uw_st // sum_uw_n,
                " row_total=",
                sum_uw_row // sum_uw_n,
                " x8_rows=",
                (sum_uw_row // sum_uw_n) * 8,
            )
        if has_tile_stamps:
            print(
                "  avg/kvi (n=",
                sum_n,
                "): dma_wait=",
                sum_dma // sum_n,
                " kv_conv=",
                sum_kvconv // sum_n,
                " qk=",
                sum_qk // sum_n,
                " mask=",
                avg_mask,
                " update=",
                avg_update,
                " smax_hvx=",
                sum_smax_hvx // sum_n,
                " pv_wait=",
                sum_pv_wait // sum_n,
                " smax+pv=",
                sum_smaxpv // sum_n,
                " hmx_pv=",
                avg_hmx_pv,
                " oacc=",
                sum_oacc // sum_n,
                " total=",
                sum_total // sum_n,
            )
            print(
                "  tile path: DMA->crouton->HMX is serial per kvi.",
                " (dma_wait + kv_conv + qk) shows the cost of an unhidden",
                " row-major-to-crouton chain when bulk pre-load is OFF.",
            )
        else:
            print(
                "  avg/kvi (n=",
                sum_n,
                "): qk=",
                sum_qk // sum_n,
                " mask=",
                avg_mask,
                " update=",
                avg_update,
                " smax_hvx=",
                sum_smax_hvx // sum_n,
                " pv_wait=",
                sum_pv_wait // sum_n,
                " smax+pv=",
                sum_smaxpv // sum_n,
                " hmx_pv=",
                avg_hmx_pv,
                " oacc=",
                sum_oacc // sum_n,
                " total=",
                sum_total // sum_n,
            )
            print(
                (
                    "  bulk path: K/V pre-converted in prologue. dma_wait +"
                    " kv_conv"
                ),
                " columns are 0 per kvi (one-time cost outside loop).",
            )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = k_host^
    _ = v_host^
    _ = o_host^


def main() raises:
    var ctx = DeviceContext.qaic()
    print("== bench_fa_prefill_hmx_profile: per-kvi PCYCLE breakdown ==")
    print("   OUTER=", OUTER, " WARMUP=", WARMUP)

    # Gemma 4 sliding-window prefill: D=256, q_len=32, kv up to 4K.
    profile_shape[head_dim=256, local_window=1024](
        ctx, kv_len=512, seed=UInt32(1), label="g4 sliding kv=512"
    )
    profile_shape[head_dim=256, local_window=1024](
        ctx, kv_len=1024, seed=UInt32(2), label="g4 sliding kv=1024"
    )
    profile_shape[head_dim=256, local_window=1024](
        ctx, kv_len=2048, seed=UInt32(3), label="g4 sliding kv=2048"
    )

    # D=256 GLOBAL (local_window=0) — apples-to-apples against the D=512
    # global rows below, no all-masked-row fast path, only D differs. BN
    # comes from `fa_kv_tile_rows`: 256 here, and for D=512 512 on a 16 MiB
    # VTCM target but 256 on an 8 MiB one, so whether this comparison holds
    # BN constant depends on the target.
    profile_shape[head_dim=256](
        ctx, kv_len=1024, seed=UInt32(21), label="g4 D256 global  kv=1024"
    )
    profile_shape[head_dim=256](
        ctx, kv_len=2048, seed=UInt32(22), label="g4 D256 global  kv=2048"
    )

    # Gemma 4 global prefill: D=512, q_len=32, kv up to 2K.
    profile_shape[head_dim=512](
        ctx, kv_len=512, seed=UInt32(4), label="g4 global  kv=512"
    )
    profile_shape[head_dim=512](
        ctx, kv_len=1024, seed=UInt32(5), label="g4 global  kv=1024"
    )
    profile_shape[head_dim=512](
        ctx, kv_len=2048, seed=UInt32(6), label="g4 global  kv=2048"
    )

    # Tile-path shapes: D=512 kv >= 3328 overflows the 3 MiB bulk-fits
    # budget so `_fa_per_tile_body` runs its own DMA + crouton convert per
    # kvi. This is where Qualcomm's "DMA -> T4 -> T0-T3 crouton -> HMX"
    # serial chain is actually visible — slots 1 (after DMA wait) and 2
    # (after crouton convert) get stamped here, exposing those phases in
    # the avg/kvi readout.
    profile_shape[head_dim=512](
        ctx, kv_len=4096, seed=UInt32(7), label="g4 global  kv=4096 (tile path)"
    )
    profile_shape[head_dim=512](
        ctx, kv_len=8192, seed=UInt32(8), label="g4 global  kv=8192 (tile path)"
    )

    # GPT-2 prefill: D=64, no sliding window. Used to measure Option E's
    # benefit on shapes where d_col_vecs=2 (vs 16 for D=512) — pair-batched
    # O_acc has much less inner work to amortise here.
    profile_shape[head_dim=64](
        ctx, kv_len=128, seed=UInt32(9), label="gpt2 D=64 kv=128"
    )
    profile_shape[head_dim=64](
        ctx, kv_len=512, seed=UInt32(10), label="gpt2 D=64 kv=512"
    )
    profile_shape[head_dim=64](
        ctx, kv_len=1024, seed=UInt32(11), label="gpt2 D=64 kv=1024"
    )

    # Multi-Q n_q_tile sweep on the D=512 tile path. q_len=256 = 8*BM so
    # num_q_tiles=8 fits one full pack at every n_q_tile ∈ {1, 2, 4, 8}.
    # avg/kvi here is total cycles for ONE multi-Q dispatch covering n_q_tile
    # Q-tiles — divide by n_q_tile to get per-Q-tile cycles for the A/B.
    print()
    print("== n_q_tile sweep (D=512 tile path, q_len=256 = 8*BM) ==")
    profile_shape[head_dim=512, n_q_tile=1](
        ctx,
        kv_len=4096,
        seed=UInt32(20),
        label="sweep kv=4096 n_q=1",
        q_len_override=256,
    )
    profile_shape[head_dim=512, n_q_tile=2](
        ctx,
        kv_len=4096,
        seed=UInt32(21),
        label="sweep kv=4096 n_q=2",
        q_len_override=256,
    )
    profile_shape[head_dim=512, n_q_tile=4](
        ctx,
        kv_len=4096,
        seed=UInt32(22),
        label="sweep kv=4096 n_q=4",
        q_len_override=256,
    )
    profile_shape[head_dim=512, n_q_tile=8](
        ctx,
        kv_len=4096,
        seed=UInt32(23),
        label="sweep kv=4096 n_q=8",
        q_len_override=256,
    )
    profile_shape[head_dim=512, n_q_tile=1](
        ctx,
        kv_len=8192,
        seed=UInt32(30),
        label="sweep kv=8192 n_q=1",
        q_len_override=256,
    )
    profile_shape[head_dim=512, n_q_tile=2](
        ctx,
        kv_len=8192,
        seed=UInt32(31),
        label="sweep kv=8192 n_q=2",
        q_len_override=256,
    )
    profile_shape[head_dim=512, n_q_tile=4](
        ctx,
        kv_len=8192,
        seed=UInt32(32),
        label="sweep kv=8192 n_q=4",
        q_len_override=256,
    )
    profile_shape[head_dim=512, n_q_tile=8](
        ctx,
        kv_len=8192,
        seed=UInt32(33),
        label="sweep kv=8192 n_q=8",
        q_len_override=256,
    )
