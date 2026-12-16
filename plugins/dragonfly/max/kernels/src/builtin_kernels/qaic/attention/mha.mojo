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

from qaic_max import NPUExecutionConfiguration

from qaic_std.hmx import (
    HMX_ALIGNMENT,
    HMXMatmulDims,
    hmx_flat_dims_yd,
    hmx_matmul_bias_init_16b,
)
from qaic_std.qshim import (
    qshim_get_thread_id,
    qshim_udma_wait,
)
from qaic_std.vtcm import VTCMAllocator
from qaic_std.target import hmx_thread_id, npu_core_idx, npu_thread_idx
from qaic_max.target import NPU_ALL_THREADS
from max.gpu.host import DeviceContext, Dim
from std.math import ceildiv
from std.memory import AddressSpace
from std.sys import simd_width_of, size_of
from std.utils.numerics import min_or_neg_inf

import extensibility
from extensibility import (
    Input,
    MutableInput,
    Output,
    Tensor,
    TileTensorable,
)
from layout import TensorLayout, TileTensor

from .._device import DRAGONFLY
from ..softmax.only_softmax import OnlineState
from qaic_max.sync import sync_threads
from ..utils import pointer_tile, DRAGONFLY_VTCM_BYTES, global_barrier
from qaic_std.dma import DMAOps

from .online_softmax import FA_O_ACC_DTYPE, FA_STATE_DTYPE
from ._mha_per_tile import (
    BM,
    BN,
    FA_NUM_CORES,
    FA_NUM_HVX,
    FA_PREFILL_NUM_HVX,
    FAPerQContext,
    KV_RING_STAGES,
    PV_STAGES,
    SP_STAGES,
    _fa_bulk_load_and_convert_kv,
    _fa_per_tile_body,
    _make_q1_ctx,
    fa_thread_mask,
)

from .fa_decode_hvx import fa_decode_hvx


comptime _FA_VTCM_CAP = DRAGONFLY_VTCM_BYTES - (256 << 10)
"""VTCM `flash_attention` may take: the core's, less what it leaves the
runtime."""

comptime _FA_N_Q_TILE = 4
"""Default tile-path multi-Q pack size of `flash_attention`."""

comptime _FA_MAX_Q_TILE = 32
"""Largest multi-Q pack the dispatcher considers for a shape."""


def _hmx_aligned(num_bytes: Int) -> Int:
    return ceildiv(num_bytes, HMX_ALIGNMENT) * HMX_ALIGNMENT


def _fa_vtcm_bytes[
    dtype: DType, head_dim: Int, n_q_tile: Int
](kv_tile_rows: Int, bulk_kv_bytes: Int) -> Int:
    """Returns an upper bound on the VTCM `flash_attention` allocates.

    Mirrors its allocations, each rounded up to `HMX_ALIGNMENT`.

    Args:
        kv_tile_rows: The K/V tile rows (`_BN`).
        bulk_kv_bytes: The size of each resident K and V array on the bulk
            path, or 0 for the tile path's K/V crouton ring.

    Returns:
        The VTCM bytes.
    """
    comptime DT = size_of[Scalar[dtype]]()
    comptime D = head_dim
    var per_q = (
        2 * _hmx_aligned(BM * D * DT)  # Q_rm, Q_cr
        + 2 * SP_STAGES * _hmx_aligned(BM * kv_tile_rows * DT)  # S, P
        + _hmx_aligned(PV_STAGES * BM * D * DT)  # PV_cr
        + _hmx_aligned(BM * D * size_of[Scalar[FA_O_ACC_DTYPE]]())  # O_acc
        + _hmx_aligned(BM * D * DT)  # O_rm
        + _hmx_aligned(BM * size_of[OnlineState[FA_STATE_DTYPE, 1]]())
        + _hmx_aligned(BM * DT)  # correction
    )
    var kv_tile = _hmx_aligned(kv_tile_rows * D * DT)
    var kv = 2 * KV_RING_STAGES * kv_tile  # K_rm, V_rm
    if bulk_kv_bytes == 0:
        kv += 2 * KV_RING_STAGES * kv_tile  # K_cr, V_cr
    else:
        kv += 2 * _hmx_aligned(bulk_kv_bytes)
    return n_q_tile * per_q + kv


def fa_kv_tile_rows[dtype: DType, head_dim: Int, n_q_tile: Int]() -> Int:
    """Returns the K/V tile rows `flash_attention` uses, or 0 if none fits.

    `head_dim` rows halve the K/V tile count against 64 rows at D >= 128,
    which amortises the per-tile softmax, HMX dispatch and barrier cost. When
    the tile path's ring of `head_dim`-row tiles does not fit the target's
    VTCM (D=512 on an 8 MiB core), the rows halve until it does, down to 64.
    """
    var rows = ceildiv(head_dim, 64) * 64
    # D=96 is the vision head. Its 128-row tile leaves too much per-tile
    # barrier/softmax overhead; 256 fits the streaming ring even at Q pack 32.
    if head_dim == 96:
        rows = 256
    while _fa_vtcm_bytes[dtype, head_dim, n_q_tile](rows, 0) > _FA_VTCM_CAP:
        if rows // 2 < 64:
            return 0
        rows //= 2
    return rows


def _fa_q_tile_fits[
    dtype: DType, head_dim: Int, n_q_tile: Int, bn: Int
]() -> Bool:
    """Whether `n_q_tile` Q slots fit without shrinking the chosen K/V tile."""
    return _fa_vtcm_bytes[dtype, head_dim, n_q_tile](bn, 0) <= _FA_VTCM_CAP


def _fa_q_tile_for[dtype: DType, head_dim: Int, bn: Int]() -> Int:
    """Largest Q pack that fits VTCM at the K/V tile `bn` selected for 4.

    Keeping `bn` fixed makes the body's own `fa_kv_tile_rows` resolve to the
    same tile, so the host-side fit check and the device allocation agree.
    """
    comptime if _fa_q_tile_fits[dtype, head_dim, _FA_MAX_Q_TILE, bn]():
        return _FA_MAX_Q_TILE
    comptime if _fa_q_tile_fits[dtype, head_dim, 16, bn]():
        return 16
    comptime if _fa_q_tile_fits[dtype, head_dim, 8, bn]():
        return 8
    return _FA_N_Q_TILE


def _fa_kv_tile_for[
    dtype: DType, head_dim: Int, n_q_tile: Int, bn_override: Int
]() -> Int:
    """K/V tile rows for a shape, or the bench's explicit override."""
    comptime if bn_override != 0:
        comptime assert (
            bn_override % 64 == 0
        ), "K/V tile rows must be 64-aligned"
        comptime assert (
            _fa_vtcm_bytes[dtype, head_dim, n_q_tile](bn_override, 0)
            <= _FA_VTCM_CAP
        ), "K/V tile override does not fit VTCM"
        return bn_override
    return fa_kv_tile_rows[dtype, head_dim, n_q_tile]()


def _fa_dispatch_bn[dtype: DType, head_dim: Int, causal: Bool = True]() -> Int:
    """K/V tile rows for the dense dispatcher.

    D=96 uses 512; D=128 uses 512 non-causal or 256 causal.
    """
    comptime if head_dim == 96:
        comptime assert (
            _fa_vtcm_bytes[dtype, head_dim, 4](512, 0) <= _FA_VTCM_CAP
        ), "D96 BN512 does not fit with Q pack 4"
        comptime assert (
            _fa_vtcm_bytes[dtype, head_dim, 16](512, 0) <= _FA_VTCM_CAP
        ), "D96 BN512 does not fit with Q pack 16"
        return 512
    comptime if head_dim == 128:
        comptime if causal:
            comptime assert (
                _fa_vtcm_bytes[dtype, head_dim, 32](256, 0) <= _FA_VTCM_CAP
            ), "D128 causal BN256 does not fit with Q pack 32"
            return 256
        else:
            comptime assert (
                _fa_vtcm_bytes[dtype, head_dim, 16](512, 0) <= _FA_VTCM_CAP
            ), "D128 non-causal BN512 does not fit with Q pack 16"
            return 512
    return fa_kv_tile_rows[dtype, head_dim, _FA_N_Q_TILE]()


@inline(.never)
def flash_attention[
    dtype: DType,
    //,
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    seq_len: Int,
    n_kv_heads: Int = n_heads,
    causal: Bool = True,
    q_row_stride_elems: Int = n_heads * head_dim,
    kv_row_stride_elems: Int = n_kv_heads * head_dim,
    o_row_stride_elems: Int = n_heads * head_dim,
    local_window: Int = 0,
    instrumented: Bool = False,
    interleaved_softmax: Bool = False,
    lazy_rescale_threshold: Float32 = 5.5,
    # Tile-path multi-Q pack size. The dispatcher packs n_q_tile consecutive
    # kv_h-sharing work units into one body call so per-kvi kv_conv amortises.
    # Default 4 is the fastest pack size the bench harness found; it sweeps
    # {1, 2, 4, 8} to re-validate.
    n_q_tile: Int = _FA_N_Q_TILE,
    # Bench-only K/V tile override; 0 uses `fa_kv_tile_rows`.
    bn_override: Int = 0,
    # HVX threads the per-tile work splits over; the launch must include them.
    num_hvx: Int = FA_NUM_HVX,
](
    q: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    k: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    v: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    q_len: Int,
    kv_len: Int,
    current_t: Int,
    scale: Scalar[dtype],
    tile_ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin] = Pointer[
        UInt64, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
):
    """HMX FlashAttention prefill (q_len > 1). Causal mask, GQA, online softmax.

    Q/K/V/O point at head 0. Row strides default to BSHD (H*D, Hkv*D); pass
    (H+2*Hkv)*D for all three to read from an interleaved QKV buffer.
    `local_window > 0` enables sliding-window causal masking. Set `causal` to
    false for full non-causal attention.

    Decode (q_len == 1) goes through `fa_decode_hvx` directly.
    """
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime group_size = H // Hkv
    comptime D = head_dim
    comptime S = seq_len
    comptime State = OnlineState[FA_STATE_DTYPE, 1]
    comptime DT_BYTES = size_of[Scalar[dtype]]()
    comptime _BN: Int = _fa_kv_tile_for[
        dtype, head_dim, n_q_tile, bn_override
    ]()
    comptime assert _BN > 0, "flash_attention: no K/V tile fits VTCM"

    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())

    var hmx_tid = UInt32(hmx_thread_id())
    var is_hmx = thread_id == hmx_tid
    var is_dma = is_hmx
    # HVX is the low `num_hvx` compute threads, which may be fewer than the
    # arch's native `num_hvx_threads()`. The dedicated
    # DMA thread sits above them and must not claim an HVX row slice (the
    # per-tile helpers partition as `thread_id * (BM // num_hvx)`, so a thread
    # id >= num_hvx would write past the BM-row S/P/O buffers).
    var is_hvx = thread_id < UInt32(num_hvx)
    if not (is_hvx or is_hmx):
        return

    # GQA-aware work distribution: (kv_h, group_idx, t).
    # w_per_kvh = group_size * num_q_tiles places consecutive w values on the
    # same kv_h, so the bulk K/V tile for kv_h stays warm across the whole
    # `(group_idx, t)` inner range.
    # Decomposition (each thread evaluates identically): kv_h = w // w_per_kvh,
    # group_idx = (w % w_per_kvh) // num_q_tiles, t = w % num_q_tiles,
    # h = kv_h * group_size + group_idx.
    var num_q_tiles = ceildiv(q_len, BM)
    var w_per_kvh = group_size * num_q_tiles
    var total_work = Hkv * w_per_kvh
    var work_per_core = ceildiv(total_work, num_cores)
    var w_start = core_id * work_per_core
    if w_start >= total_work:
        return
    var w_end = w_start + work_per_core
    if w_end > total_work:
        w_end = total_work

    # VTCM layout:
    #   Q_rm, Q_cr:                BM x D x DT
    #   K_rm, K_cr x KV_RING_STAGES: BN x D x DT (tile-path ring)
    #   V_rm, V_cr x KV_RING_STAGES: BN x D x DT (tile-path ring)
    #   K_cr_bulk, V_cr_bulk:      ceildiv(kv_len, BN) * BN x D x DT
    #     (bulk residency target; only allocated when bulk_fits)
    #   S, P x SP_STAGES:          BM x BN x DT
    #   PV_cr, O_rm:               BM x D x DT
    #   O_acc:                     BM x D x sizeof(FA_O_ACC_DTYPE)
    #   running_state:             BM x sizeof(State)
    #   correction:                BM x DT
    #
    # Bulk K/V is resident only when the whole layout fits; the release
    # allocator does not bounds-check, so `_fa_vtcm_bytes` mirrors it.
    var num_kv_tiles_full = ceildiv(kv_len, _BN)
    var bulk_kv_bytes = num_kv_tiles_full * _BN * D * DT_BYTES
    var bulk_fits = (
        _fa_vtcm_bytes[dtype, D, n_q_tile](_BN, bulk_kv_bytes) <= _FA_VTCM_CAP
    )

    var vtcm = VTCMAllocator[Scalar[dtype], HMX_ALIGNMENT]()
    # Per-Q VTCM state: every per-Q slot is allocated n_q_tile times so the
    # tile-path multi-Q dispatch can pack n_q_tile Q-tiles into one body
    # call without re-allocating. The bulk path and single-Q fallback use
    # slot 0 only.
    var Q_rm_arr = Array[Int, n_q_tile](fill=Int(0))
    var Q_cr_arr = Array[Int, n_q_tile](fill=Int(0))
    comptime for _qi in range(n_q_tile):
        Q_rm_arr[_qi] = Int(vtcm.alloc(BM * D))
    comptime for _qi in range(n_q_tile):
        Q_cr_arr[_qi] = Int(vtcm.alloc(BM * D))
    # K_rm / V_rm always allocated: the bulk loader uses them as DMA
    # staging (DDR -> K_rm -> HMX-convert -> K_cr_bulk). K_cr / V_cr
    # crouton rings are tile-path only — skip allocating them when the
    # bulk path is selected.
    var K_rm_addr = Array[Int, KV_RING_STAGES](fill=Int(0))
    var K_cr_addr = Array[Int, KV_RING_STAGES](fill=Int(0))
    var V_rm_addr = Array[Int, KV_RING_STAGES](fill=Int(0))
    var V_cr_addr = Array[Int, KV_RING_STAGES](fill=Int(0))
    for _s in range(KV_RING_STAGES):
        K_rm_addr[_s] = Int(vtcm.alloc(_BN * D))
    for _s in range(KV_RING_STAGES):
        V_rm_addr[_s] = Int(vtcm.alloc(_BN * D))
    if not bulk_fits:
        for _s in range(KV_RING_STAGES):
            K_cr_addr[_s] = Int(vtcm.alloc(_BN * D))
        for _s in range(KV_RING_STAGES):
            V_cr_addr[_s] = Int(vtcm.alloc(_BN * D))
    # Bulk K_cr / V_cr: only allocated when bulk_fits. For shapes that
    # overflow (D=512 + long kv > 2048 under the tightened budget), the
    # tile-path multi-Q dispatch takes over.
    var K_cr_bulk_addr: Int = 0
    var V_cr_bulk_addr: Int = 0
    if bulk_fits:
        K_cr_bulk_addr = Int(vtcm.alloc[UInt8](bulk_kv_bytes))
        V_cr_bulk_addr = Int(vtcm.alloc[UInt8](bulk_kv_bytes))
    # Per-Q S/P ring (n_q_tile × SP_STAGES × BM × _BN). Stored as a flat
    # Array indexed as [q * SP_STAGES + s]; the per-Q dispatch
    # re-packs the inner SP_STAGES slice into a FAPerQContext field below.
    var S_addr_flat = Array[Int, SP_STAGES * n_q_tile](fill=Int(0))
    var P_addr_flat = Array[Int, SP_STAGES * n_q_tile](fill=Int(0))
    comptime for _qi in range(n_q_tile):
        for _s in range(SP_STAGES):
            S_addr_flat[_qi * SP_STAGES + _s] = Int(vtcm.alloc(BM * _BN))
    comptime for _qi in range(n_q_tile):
        for _s in range(SP_STAGES):
            P_addr_flat[_qi * SP_STAGES + _s] = Int(vtcm.alloc(BM * _BN))
    var PV_cr_arr = Array[Int, n_q_tile](fill=Int(0))
    var O_acc_cr_arr = Array[Int, n_q_tile](fill=Int(0))
    var O_rm_arr = Array[Int, n_q_tile](fill=Int(0))
    comptime for _qi in range(n_q_tile):
        PV_cr_arr[_qi] = Int(vtcm.alloc(PV_STAGES * BM * D))
    comptime for _qi in range(n_q_tile):
        O_acc_cr_arr[_qi] = Int(vtcm.alloc[Scalar[FA_O_ACC_DTYPE]](BM * D))
    comptime for _qi in range(n_q_tile):
        O_rm_arr[_qi] = Int(vtcm.alloc(BM * D))
    var rs_arr = Array[Int, n_q_tile](fill=Int(0))
    var corr_arr = Array[Int, n_q_tile](fill=Int(0))
    comptime for _qi in range(n_q_tile):
        rs_arr[_qi] = Int(vtcm.alloc[State, 8](BM))
    comptime for _qi in range(n_q_tile):
        corr_arr[_qi] = Int(vtcm.alloc[alignment=8](BM))

    # Slot-0 aliases for the bulk path / single-Q fallback. Keep the
    # familiar names so the bulk-path dispatch below reads exactly like
    # the pre-multi-Q code.
    var Q_rm = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=Q_rm_arr[0]
    )
    var Q_cr = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=Q_cr_arr[0]
    )
    var PV_cr = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=PV_cr_arr[0]
    )
    var O_acc_cr = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=O_acc_cr_arr[0]
    )
    var O_rm = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=O_rm_arr[0]
    )
    var S_addr = Array[Int, SP_STAGES](fill=Int(0))
    var P_addr = Array[Int, SP_STAGES](fill=Int(0))
    for _s in range(SP_STAGES):
        S_addr[_s] = S_addr_flat[_s]
        P_addr[_s] = P_addr_flat[_s]
    var rs = Pointer[State, MutUnsafeAnyOrigin](unsafe_from_address=rs_arr[0])
    var corr = Pointer[Scalar[dtype], MutUnsafeAnyOrigin](
        unsafe_from_address=corr_arr[0]
    )

    if is_hmx:
        _ = hmx_matmul_bias_init_16b()
    sync_threads[Int(fa_thread_mask[num_hvx]())](thread_id)

    var q_flat = hmx_flat_dims_yd(BM, D)
    var qk_dims = HMXMatmulDims(BM, _BN, D)
    var pv_dims = HMXMatmulDims(BM, D, _BN)

    # Bulk path when bulk_fits, tile path otherwise. Both
    # bodies are compiled into the binary; the runtime branch selects per
    # call. For the bulk path the helper fires only on kv_h transitions
    # (prev_kv_h tracking) so K_cr_bulk / V_cr_bulk stay warm across all
    # (group_idx, t) work units that share a kv_h. Correct for any work
    # distribution, including shapes where work_per_core > w_per_kvh.
    if bulk_fits:
        var prev_kv_h: Int = -1
        for w in range(w_start, w_end):
            var kv_h, rem = divmod(w, w_per_kvh)
            var group_idx, t = divmod(rem, num_q_tiles)
            var h = kv_h * group_size + group_idx
            var q_head_ddr = q.unsafe_offset(h * D)
            var k_head_ddr = k.unsafe_offset(kv_h * D)
            var v_head_ddr = v.unsafe_offset(kv_h * D)
            var out_head_ddr = output.unsafe_offset(h * D)

            if kv_h != prev_kv_h:
                _fa_bulk_load_and_convert_kv[
                    num_hvx=num_hvx,
                    head_dim=D,
                    kv_row_stride_elems=kv_row_stride_elems,
                    _BN=_BN,
                ](
                    k_head_ddr,
                    v_head_ddr,
                    kv_len,
                    K_rm_addr,
                    V_rm_addr,
                    K_cr_bulk_addr,
                    V_cr_bulk_addr,
                    qk_dims.weight,
                    pv_dims.weight,
                    thread_id,
                    is_dma,
                )
                prev_kv_h = kv_h

            _fa_per_tile_body[
                num_hvx=num_hvx,
                head_dim=D,
                q_row_stride_elems=q_row_stride_elems,
                kv_row_stride_elems=kv_row_stride_elems,
                o_row_stride_elems=o_row_stride_elems,
                local_window=local_window,
                causal=causal,
                kv_pre_converted=True,
                instrumented=instrumented,
                interleaved_softmax=interleaved_softmax,
                lazy_rescale_threshold=lazy_rescale_threshold,
                _BN=_BN,
            ](
                _make_q1_ctx(
                    q_head_ddr,
                    out_head_ddr,
                    Q_rm,
                    Q_cr,
                    S_addr,
                    P_addr,
                    PV_cr,
                    O_acc_cr,
                    O_rm,
                    rs,
                    corr,
                    t,
                ),
                k_head_ddr,
                v_head_ddr,
                q_len,
                kv_len,
                current_t,
                K_rm_addr,
                K_cr_addr,
                V_rm_addr,
                V_cr_addr,
                q_flat,
                qk_dims,
                pv_dims,
                thread_id,
                is_hmx,
                is_dma,
                is_hvx,
                scale,
                K_cr_bulk_addr=K_cr_bulk_addr,
                V_cr_bulk_addr=V_cr_bulk_addr,
                tile_ts_buf=tile_ts_buf,
            )
    else:
        # Tile-path fallback for D=512 + long kv (or any shape where bulk
        # overflows VTCM). Multi-Q pack: process n_q_tile consecutive w
        # values sharing the same kv_h in one body call. Per-kvi K/V crouton
        # convert amortises across the n_q_tile Q-tiles. Single-Q fallback
        # for non-packable runs (kv_h boundary mid-pack or remainder < n_q_tile).
        var w = w_start
        while w < w_end:
            var n_remaining = w_end - w
            var kv_h_first = w // w_per_kvh
            # Try a multi-Q pack of n_q_tile consecutive w sharing kv_h.
            var can_pack = False
            if n_remaining >= n_q_tile:
                var kv_h_last = (w + n_q_tile - 1) // w_per_kvh
                if kv_h_first == kv_h_last:
                    can_pack = True
            if can_pack:
                var k_head_ddr = k.unsafe_offset(kv_h_first * D)
                var v_head_ddr = v.unsafe_offset(kv_h_first * D)
                var q_ctx = Array[FAPerQContext[dtype], n_q_tile](
                    fill=FAPerQContext[dtype]()
                )
                comptime for qi in range(n_q_tile):
                    var w_q = w + qi
                    var rem_q = w_q % w_per_kvh
                    var group_idx_q, t_q = divmod(rem_q, num_q_tiles)
                    var h_q = kv_h_first * group_size + group_idx_q
                    var S_addr_q = Array[Int, SP_STAGES](fill=Int(0))
                    var P_addr_q = Array[Int, SP_STAGES](fill=Int(0))
                    for _s in range(SP_STAGES):
                        S_addr_q[_s] = S_addr_flat[qi * SP_STAGES + _s]
                        P_addr_q[_s] = P_addr_flat[qi * SP_STAGES + _s]
                    q_ctx[qi] = FAPerQContext[dtype](
                        q_head_ddr=q.unsafe_offset(h_q * D),
                        out_head_ddr=output.unsafe_offset(h_q * D),
                        Q_rm=Q_rm_arr[qi],
                        Q_cr=Q_cr_arr[qi],
                        S_addr=S_addr_q,
                        P_addr=P_addr_q,
                        PV_cr=PV_cr_arr[qi],
                        O_acc_cr=O_acc_cr_arr[qi],
                        O_rm=O_rm_arr[qi],
                        rs=Pointer[State, MutUnsafeAnyOrigin](
                            unsafe_from_address=rs_arr[qi]
                        ),
                        corr=Pointer[Scalar[dtype], MutUnsafeAnyOrigin](
                            unsafe_from_address=corr_arr[qi]
                        ),
                        t=t_q,
                    )
                _fa_per_tile_body[
                    num_hvx=num_hvx,
                    head_dim=D,
                    q_row_stride_elems=q_row_stride_elems,
                    kv_row_stride_elems=kv_row_stride_elems,
                    o_row_stride_elems=o_row_stride_elems,
                    local_window=local_window,
                    causal=causal,
                    instrumented=instrumented,
                    interleaved_softmax=interleaved_softmax,
                    lazy_rescale_threshold=lazy_rescale_threshold,
                    N_Q=n_q_tile,
                    _BN=_BN,
                ](
                    q_ctx,
                    k_head_ddr,
                    v_head_ddr,
                    q_len,
                    kv_len,
                    current_t,
                    K_rm_addr,
                    K_cr_addr,
                    V_rm_addr,
                    V_cr_addr,
                    q_flat,
                    qk_dims,
                    pv_dims,
                    thread_id,
                    is_hmx,
                    is_dma,
                    is_hvx,
                    scale,
                    tile_ts_buf=tile_ts_buf,
                )
                w += n_q_tile
                continue
            # Single-Q fallback (uses slot-0 aliases).
            var kv_h = kv_h_first
            var rem = w % w_per_kvh
            var group_idx, t = divmod(rem, num_q_tiles)
            var h = kv_h * group_size + group_idx
            var q_head_ddr = q.unsafe_offset(h * D)
            var k_head_ddr = k.unsafe_offset(kv_h * D)
            var v_head_ddr = v.unsafe_offset(kv_h * D)
            var out_head_ddr = output.unsafe_offset(h * D)
            _fa_per_tile_body[
                num_hvx=num_hvx,
                head_dim=D,
                q_row_stride_elems=q_row_stride_elems,
                kv_row_stride_elems=kv_row_stride_elems,
                o_row_stride_elems=o_row_stride_elems,
                local_window=local_window,
                causal=causal,
                instrumented=instrumented,
                interleaved_softmax=interleaved_softmax,
                lazy_rescale_threshold=lazy_rescale_threshold,
                _BN=_BN,
            ](
                _make_q1_ctx(
                    q_head_ddr,
                    out_head_ddr,
                    Q_rm,
                    Q_cr,
                    S_addr,
                    P_addr,
                    PV_cr,
                    O_acc_cr,
                    O_rm,
                    rs,
                    corr,
                    t,
                ),
                k_head_ddr,
                v_head_ddr,
                q_len,
                kv_len,
                current_t,
                K_rm_addr,
                K_cr_addr,
                V_rm_addr,
                V_cr_addr,
                q_flat,
                qk_dims,
                pv_dims,
                thread_id,
                is_hmx,
                is_dma,
                is_hvx,
                scale,
                tile_ts_buf=tile_ts_buf,
            )
            w += 1


# Per-batch BSHD prefill dispatch; specialises flash_attention on (H, Hkv, D).
# Decode counterpart is `flash_attention_decode_dispatch`. Mirrors B200's MHA
# prefill / decode split so prefill tuning (BN, KV_RING_STAGES, VTCM layout) can't
# shift the decode launch path via shared-ELF drift.
def flash_attention_dispatch[
    output_dtype: DType,
    q_dtype: DType,
    k_dtype: DType,
    v_dtype: DType,
    output_layout: TensorLayout,
    q_layout: TensorLayout,
    k_layout: TensorLayout,
    v_layout: TensorLayout,
    //,
    num_cores: Int,
    local_window: Int = 0,
    causal: Bool = True,
    interleaved_softmax: Bool = True,
](
    output: TileTensor[output_dtype, output_layout, origin=MutUnsafeAnyOrigin],
    q: TileTensor[q_dtype, q_layout, origin=MutUnsafeAnyOrigin],
    k: TileTensor[k_dtype, k_layout, origin=MutUnsafeAnyOrigin],
    v: TileTensor[v_dtype, v_layout, origin=MutUnsafeAnyOrigin],
    scale: Float16,
    ctx: DeviceContext,
) raises:
    comptime assert (
        output_dtype == .float16
        and q_dtype == .float16
        and k_dtype == .float16
        and v_dtype == .float16
    ), "qaic FA: fp16 only"
    comptime H = q.static_shape[2]
    comptime Hkv = k.static_shape[2]
    comptime D = q.static_shape[3]

    var B = Int(q.dim[0]())
    var S_q = Int(q.dim[1]())
    var S_kv = Int(k.dim[1]())
    comptime masked = causal or local_window > 0
    if masked and S_q > S_kv:
        raise Error("flash_attention_dispatch: query length exceeds key length")
    # Causal/window masks right-align query rows to the keys; unmasked rows
    # attend every key, so extra (padding) query rows are allowed.
    var current_t = max(S_kv - S_q, 0)

    # Reject a head_dim whose layout cannot fit VTCM here, on the host: the
    # kernel's VTCM allocator does not check its bound in release builds.
    comptime BN = _fa_dispatch_bn[DType.float16, D, causal]()
    comptime if BN == 0:
        raise Error(
            "flash_attention_dispatch: no K/V tile fits VTCM at head_dim ",
            D,
        )
    else:
        var bshd_q_slice = S_q * H * D
        var bshd_kv_slice = S_kv * Hkv * D

        comptime NQ = _fa_q_tile_for[DType.float16, D, BN]()
        comptime kernel = flash_attention[
            dtype=DType.float16,
            num_cores=num_cores,
            n_heads=H,
            head_dim=D,
            seq_len=128,
            n_kv_heads=Hkv,
            local_window=local_window,
            causal=causal,
            interleaved_softmax=interleaved_softmax,
            n_q_tile=NQ,
            bn_override=BN,
            num_hvx=FA_PREFILL_NUM_HVX,
        ]
        var compiled = ctx.compile_function[kernel]()
        comptime if D == 96 and not causal:
            # Bulk K/V needs NQ<=3 at S=16,384; NQ=2 keeps it resident.
            # Larger S falls back because the bulk layout no longer fits.
            comptime bulk_kernel = flash_attention[
                dtype=DType.float16,
                num_cores=num_cores,
                n_heads=H,
                head_dim=D,
                seq_len=128,
                n_kv_heads=Hkv,
                local_window=local_window,
                causal=causal,
                interleaved_softmax=interleaved_softmax,
                n_q_tile=2,
                bn_override=BN,
                num_hvx=FA_PREFILL_NUM_HVX,
            ]
            var bulk_compiled = ctx.compile_function[bulk_kernel]()
            var use_bulk = S_kv <= 16384
            for b in range(B):
                if use_bulk:
                    ctx.enqueue_function(
                        bulk_compiled,
                        q.as_unsafe_any_origin()
                        .unsafe_ptr()
                        .unsafe_offset(b * bshd_q_slice),
                        k.as_unsafe_any_origin()
                        .unsafe_ptr()
                        .unsafe_offset(b * bshd_kv_slice),
                        v.as_unsafe_any_origin()
                        .unsafe_ptr()
                        .unsafe_offset(b * bshd_kv_slice),
                        output.as_unsafe_any_origin()
                        .unsafe_ptr()
                        .unsafe_offset(b * bshd_q_slice),
                        S_q,
                        S_kv,
                        current_t,
                        scale,
                        Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
                        grid_dim=Dim(num_cores),
                        block_dim=Dim(NPU_ALL_THREADS),
                    )
                else:
                    ctx.enqueue_function(
                        compiled,
                        q.as_unsafe_any_origin()
                        .unsafe_ptr()
                        .unsafe_offset(b * bshd_q_slice),
                        k.as_unsafe_any_origin()
                        .unsafe_ptr()
                        .unsafe_offset(b * bshd_kv_slice),
                        v.as_unsafe_any_origin()
                        .unsafe_ptr()
                        .unsafe_offset(b * bshd_kv_slice),
                        output.as_unsafe_any_origin()
                        .unsafe_ptr()
                        .unsafe_offset(b * bshd_q_slice),
                        S_q,
                        S_kv,
                        current_t,
                        scale,
                        Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
                        grid_dim=Dim(num_cores),
                        block_dim=Dim(NPU_ALL_THREADS),
                    )
            return
        for b in range(B):
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=num_cores),
                compiled,
                q.as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_offset(b * bshd_q_slice),
                k.as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_offset(b * bshd_kv_slice),
                v.as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_offset(b * bshd_kv_slice),
                output.as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_offset(b * bshd_q_slice),
                S_q,
                S_kv,
                current_t,
                scale,
                Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
            )


@extensibility.register("qaic_flash_attention", DRAGONFLY)
struct QaicFlashAttention:
    """QAIC FlashAttention. BSHD `[B, S, H, D]` Q/O, `[B, S, Hkv, D]` K/V.

    `mask` is ignored — flash_attention synthesizes a causal mask internally.
    """

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        k: Some[Input & Tensor],
        v: Some[Input & Tensor],
        mask: Some[Input & Tensor],
        scale: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(v), TileTensorable)
        comptime assert conforms_to(type_of(mask), TileTensorable)
        comptime rank = type_of(output).rank
        comptime assert type_of(q).rank == rank
        comptime assert type_of(k).rank == rank
        comptime assert type_of(v).rank == rank
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "qaic_flash_attention: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert (
            type_of(output).dtype == .float16
        ), "qaic_flash_attention: fp16 only (QA100 has no bf16)"
        comptime assert (
            rank == 4
        ), "qaic_flash_attention: only rank-4 BSHD supported"

        # `mask` is unused; the kernel applies a causal mask internally.
        _ = mask

        # Pass scale inline as a scalar (broadcast on-device); a small device
        # buffer descriptor here triggers a QAIC completion-path hazard under
        # async submission ("Response hdr size is zero" / QS_ERROR).
        var scale_f16 = scale.cast[.float16]()

        # Host-side dispatch on q_len: decode (q_len==1) compiles
        # fa_decode_hvx; prefill compiles flash_attention. Separate ELFs.
        # Mirrors B200's attention.mha.ragged.paged dispatcher.
        var s_q = Int(q.shape()[1].value())
        var d = Int(q.shape()[3].value())
        var decode_ok = d == 64 or d == 256 or d == 512
        if s_q == 1 and decode_ok:
            flash_attention_decode_dispatch[num_cores=FA_NUM_CORES](
                pointer_tile(output.to_tile_tensor()),
                pointer_tile(q.to_tile_tensor()),
                pointer_tile(k.to_tile_tensor()),
                pointer_tile(v.to_tile_tensor()),
                scale_f16,
                ctx,
            )
        else:
            flash_attention_dispatch[num_cores=FA_NUM_CORES](
                pointer_tile(output.to_tile_tensor()),
                pointer_tile(q.to_tile_tensor()),
                pointer_tile(k.to_tile_tensor()),
                pointer_tile(v.to_tile_tensor()),
                scale_f16,
                ctx,
            )


# `fa_decode_hvx` is @inline(.always), so it can't be passed to
# `ctx.compile_function` directly. This @inline(.never) trampoline gives the
# decode dispatcher a stable, compilable entry point.
@inline(.never)
def _flash_attention_decode_kernel[
    dtype: DType,
    //,
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    q_row_stride_elems: Int,
    kv_row_stride_elems: Int,
    o_row_stride_elems: Int,
](
    q: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    k: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    v: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    kv_len: Int,
    scale: Scalar[dtype],
):
    fa_decode_hvx[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        q_row_stride_elems=q_row_stride_elems,
        kv_row_stride_elems=kv_row_stride_elems,
        o_row_stride_elems=o_row_stride_elems,
    ](q, k, v, output, kv_len, scale)


# Per-batch BSHD decode dispatch; specialises fa_decode_hvx on (H, Hkv, D).
# Decode counterpart to flash_attention_dispatch.
def flash_attention_decode_dispatch[
    output_dtype: DType,
    q_dtype: DType,
    k_dtype: DType,
    v_dtype: DType,
    output_layout: TensorLayout,
    q_layout: TensorLayout,
    k_layout: TensorLayout,
    v_layout: TensorLayout,
    //,
    num_cores: Int,
](
    output: TileTensor[output_dtype, output_layout, origin=MutUnsafeAnyOrigin],
    q: TileTensor[q_dtype, q_layout, origin=MutUnsafeAnyOrigin],
    k: TileTensor[k_dtype, k_layout, origin=MutUnsafeAnyOrigin],
    v: TileTensor[v_dtype, v_layout, origin=MutUnsafeAnyOrigin],
    scale: Float16,
    ctx: DeviceContext,
) raises:
    comptime assert (
        output_dtype == .float16
        and q_dtype == .float16
        and k_dtype == .float16
        and v_dtype == .float16
    ), "qaic FA decode: fp16 only"
    comptime H = q.static_shape[2]
    comptime Hkv = k.static_shape[2]
    comptime D = q.static_shape[3]
    comptime assert (
        D == 64 or D == 256 or D == 512
    ), "qaic FA decode: head_dim must be one of {64, 256, 512}"

    comptime kernel = _flash_attention_decode_kernel[
        dtype=DType.float16,
        num_cores=num_cores,
        n_heads=H,
        head_dim=D,
        n_kv_heads=Hkv,
        q_row_stride_elems=H * D,
        kv_row_stride_elems=Hkv * D,
        o_row_stride_elems=H * D,
    ]
    var compiled = ctx.compile_function[kernel]()

    var B = Int(q.dim[0]())
    var S_kv = Int(k.dim[1]())
    # Decode contract: S_q == 1 per batch.
    var bshd_q_slice = H * D
    var bshd_kv_slice = S_kv * Hkv * D

    for b in range(B):
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            compiled,
            q.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_offset(b * bshd_q_slice),
            k.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_offset(b * bshd_kv_slice),
            v.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_offset(b * bshd_kv_slice),
            output.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_offset(b * bshd_q_slice),
            S_kv,
            scale,
        )


@extensibility.register("attention.mha.no_cache", DRAGONFLY)
struct QaicMhaNoCache:
    """QAIC overlay for dense attention without a KV cache."""

    @staticmethod
    def execute[
        mask_str: StaticString,
        local_window_size: Int = -1,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        k: Some[Input & Tensor],
        v: Some[Input & Tensor],
        scale: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(v), TileTensorable)
        comptime rank = type_of(output).rank
        comptime assert type_of(q).rank == rank
        comptime assert type_of(k).rank == rank
        comptime assert type_of(v).rank == rank
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "attention.mha.no_cache on QAIC: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert rank == 4, "attention.mha.no_cache on QAIC: rank-4 only"
        comptime assert (
            type_of(output).dtype == .float16
            and type_of(q).dtype == .float16
            and type_of(k).dtype == .float16
            and type_of(v).dtype == .float16
        ), "attention.mha.no_cache on QAIC: fp16 only"
        comptime assert (
            mask_str == "causal"
            or mask_str == "null"
            or mask_str == "sliding_window_causal"
            or mask_str == "sliding_window_noncausal"
        ), "attention.mha.no_cache on QAIC: unsupported mask"

        comptime causal = (
            mask_str == "causal" or mask_str == "sliding_window_causal"
        )
        comptime window = (local_window_size if local_window_size > 0 else 0)
        flash_attention_dispatch[
            num_cores=FA_NUM_CORES,
            local_window=window,
            causal=causal,
        ](
            pointer_tile(output.to_tile_tensor()),
            pointer_tile(q.to_tile_tensor()),
            pointer_tile(k.to_tile_tensor()),
            pointer_tile(v.to_tile_tensor()),
            scale.cast[.float16](),
            ctx,
        )
