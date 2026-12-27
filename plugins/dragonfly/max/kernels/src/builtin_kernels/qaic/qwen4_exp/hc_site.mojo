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
"""The qwen4_exp hyper-connection site (`GatedResidual`) as stage bodies of a
layer kernel, for decode (a few rows) and prefill (many rows)."""

from std.math import align_up, ceildiv, exp, sqrt, tanh
from std.sys.defines import get_defined_bool, get_defined_int
from std.utils import StaticTuple

from qaic_max.qshim import hexagon_dm_wait, qshim_get_base_vtcm_addr
from qaic_max.sync import _syncht, sync_hvx_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    dma_thread_id,
    hmx_thread_id,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
    num_hvx_threads,
)
from qaic_max.vtcm import VTCMAllocator

from ..gemv import (
    gemv_batched_kernel,
    gemv_batched_prestaged_kernel,
    gemv_kernel,
    gemv_prestaged_kernel,
    gemv_vtcm_bytes,
)
from ..gemv_mxfp6 import (
    MXFP6_GEMV_WIN_CHUNKS,
    gemv_mxfp6_batched_kernel,
    gemv_mxfp6_kernel,
    _ACC_BYTES,
    _CHUNK_K,
    _HALF_LANES,
    _LANES,
    _TILE_ROWS,
)
from ..ffn_mega_moe.ffn_layer_gemv import FFN_W_MXFP8, _w_chunk_bytes
from ..gemv_mxfp8 import (
    _gemv_accumulate_mxfp8,
    _gemv_accumulate_mxfp8_batched,
    gemv_mxfp8_batched_kernel,
    gemv_mxfp8_kernel,
    gemv_mxfp8_vtcm_bytes,
)
from ..glm53.common import NUM_COMPUTE_THREADS, split_range
from ..glm53.layer_common import (
    ALLREDUCE_CHUNK_BYTES,
    F16Ptr,
    F32Ptr,
    I32Ptr,
    U8Ptr,
    U32Ptr,
    SCRATCH_ALIGN,
    Scratch,
    allreduce_end,
    core_barrier,
    gemm_fp16_stage,
    gemm_mxfp8_stage,
    max_b_scratch_bytes,
    region,
)
from ..glm53.layer_trace import _read_utimer, glm53_stamp
from ..matmul.epilogue import plain_store
from ..matmul.matmul_hmx import get_matmul_params_generic
from ..matmul.matmul_universal import DragonflyMatmulUniversal
from ..qshmem_allreduce import (
    _AR_NUM_COMPUTE_THREADS,
    qshmem_allreduce_put_body,
    qshmem_allreduce_reduce_slice,
    qshmem_allreduce_rs_body,
    qshmem_allreduce_rs_gather,
)
from ..softmax.reduce import reduce_add
from ..utils import (
    DRAGONFLY_NUM_CORES,
    DRAGONFLY_VTCM_BYTES,
    fmac_sf_hf,
    global_barrier,
)
from qaic_max.dma import DMAOps
from .layer_stream import (
    ls_line,
    ls_publish,
    ls_reset,
    ls_wait,
)
from .mc_exchange import (
    MC_STATE_BYTES,
    McCtx,
    mc_fence,
    mc_flat_gather,
    mc_init,
    mc_reduce_f32,
)
from .vtcm_map import (
    HCS_COLS,
    HCS_DOWN_BYTES,
    HCS_K_SLICE,
    HCS_SITE_BYTES,
    HCS_SLOT,
    LOW_SLOT,
    _HC,
    _HIDDEN,
    _LOWRANK,
    HCB_DOWN_SLOT,
    HCB_DOWN_SLOT_BYTES,
    NEXT_HCA_DOWN_SLOT,
    NEXT_HCA_DOWN_SLOT_BYTES,
    NORMED_SLOT,
    NORMED_SLOT_BYTES,
    RESIDENT_MAX_ROWS,
    X_SLOT,
    X_SLOT_BYTES,
    assert_below_resident,
    resident_slot,
)

comptime _VEC_W: Int = 64
"""fp16 lanes per HVX vector."""
comptime HCA_RESIDENT_VALID: Int = 1
"""`hca_flags` bit of the decode layer kernels (next-layer prefetch): the
previous launch was a decode layer kernel that left this layer's site-A
`W_down` rows in every core's `NEXT_HCA_DOWN_SLOT`."""
comptime HCA_PREFETCH_NEXT: Int = 2
"""`hca_flags` bit: this launch stages the next layer's site-A `W_down` rows
(its `next_hca_down` operand) into `NEXT_HCA_DOWN_SLOT` during the MoE's
allreduce and waits for them before it ends."""
comptime _COL_GROUP: Int = 32
"""Columns a decode worker takes at a time: 64 bytes, so every transfer of a
slice starts on a 64-byte boundary."""
comptime _TOKEN_BLOCK: Int = 8
"""Tokens of the prefill passes' inject block: `hc = 4` fp16 gains per token
make a 64-byte transfer, the DMA's alignment."""
comptime HC_DECODE_MAX_ROWS: Int = 8
"""Rows up to which the HC read takes the decode GEMV arm."""
comptime HC_WRITE_MAX_ROWS: Int = 32
"""Rows up to which `hc_write_body` splits stream rows over the workers
(decode); more rows split tokens."""
comptime _SILU_CHUNK: Int = 8192
"""fp16 elements per transfer of the prefill silu pass."""
comptime _UP_COLS: Int = 2 * _COL_GROUP
"""Columns the fused UP + mix phase takes per pass: its VTCM per thread is
bounded by `hc * _UP_COLS * lowrank` fp16 whatever the live core count."""
comptime DRAGONFLY_HC_READ_FUSED: Bool = get_defined_bool[
    "DRAGONFLY_HC_READ_FUSED", True
]()
"""The decode read's fp16 path: True (default) runs the two-barrier body
(per-core norm into `NORMED_SLOT`, DOWN GEMV, fused UP + mix); False the
five-phase body, for a stamped A/B with `-D DRAGONFLY_HC_READ_FUSED=False`."""
comptime HCA_NEXT_RESIDENT: Bool = DRAGONFLY_HC_READ_FUSED
"""Next-layer prefetch in the decode layer kernels (GDN and QSA): honours the
launch's `hca_flags` (site A's DOWN GEMV on `NEXT_HCA_DOWN_SLOT`; the next
layer's site-A `W_down` staged there during the MoE's allreduce). It needs the
fused fp16 read."""


@always_inline
def _vtcm(nbytes: Int) -> Int:
    return align_up(nbytes, HVX_VECTOR_SIZE)


struct HcSiteScratch:
    """Byte offsets of one site's regions in the arena, from `base` on: the
    normed stack, the low-rank activation (the down GEMM's output, activated
    in place), the inject dots, the gate stack and the mixed activation."""

    var total: Int
    var normed: Int
    var lowrank: Int
    var inject: Int
    var up: Int
    var x: Int

    def __init__(
        out self, base: Int, rows: Int, hidden: Int, hc: Int, lowrank: Int
    ):
        var s = Scratch()
        s.bytes = base
        self.normed = s.take(rows * hc * hidden, 2)
        self.lowrank = s.take(rows * lowrank, 2)
        self.inject = s.take(rows * hc, 2)
        self.up = s.take(rows * hc * hidden, 2)
        self.x = s.take(rows * hidden, 2)
        # The prefill passes move the inject dots in blocks of `_TOKEN_BLOCK`
        # tokens, the last one past `rows`.
        s.bytes += align_up(_TOKEN_BLOCK * hc * 2, SCRATCH_ALIGN)
        self.total = s.bytes


def hc_prefill_b_scratch_bytes(
    rows: Int, hidden: Int, hc: Int, lowrank: Int, mxfp6: Bool = False
) -> Int:
    """Bytes of the shared B grid the prefill body's two GEMMs may use. The
    MXFP6 grid is read in place, so it needs none (1 byte, never read)."""
    if mxfp6:
        return 1
    return max(
        max_b_scratch_bytes(rows, hc * hidden, lowrank),
        max_b_scratch_bytes(rows, lowrank, hc * hidden),
    )


@always_inline
def _sigmoid_f16[
    w: SIMDLength
](z: SIMD[DType.float16, w]) -> SIMD[DType.float16, w]:
    """`sigmoid(z) = (1 + tanh(z / 2)) / 2` on the fp16 vector path, the
    form `ffn_silu` uses."""
    var half = SIMD[DType.float16, w](0.5)
    return half * (SIMD[DType.float16, w](1.0) + tanh(half * z))


@always_inline
def _sigmoid_f32(z: Float32) -> Float32:
    var e = exp(-abs(z))
    return Float32(1.0) / (1 + e) if z >= 0 else e / (1 + e)


@__llvm_metadata(`llvm.hexagon_hvx`)
def _hc_norm_row(
    out_row: F16Ptr, x: F16Ptr, w: F16Ptr, hidden: Int, eps: Float32
):
    """One stream's `GroupedRMSNorm`: `x / rms(x)` rounded to fp16, times
    `fp16(1 + w)` in fp16."""
    var acc = SIMD[DType.float32, _VEC_W](0)
    for k in range(0, hidden, _VEC_W):
        var v = x.unsafe_load[width=_VEC_W](k)
        acc = fmac_sf_hf[DType.float16, _VEC_W](acc, v, v)
    var mean = reduce_add(acc)[0] / Float32(hidden)
    var inv = SIMD[DType.float32, _VEC_W](Float32(1.0) / sqrt(mean + eps))
    var one = SIMD[DType.float32, _VEC_W](1.0)
    for k in range(0, hidden, _VEC_W):
        var n = (
            x.unsafe_load[width=_VEC_W](k).cast[DType.float32]() * inv
        ).cast[DType.float16]()
        var s = (
            w.unsafe_load[width=_VEC_W](k).cast[DType.float32]() + one
        ).cast[DType.float16]()
        out_row.unsafe_store[width=_VEC_W](k, n * s)


@__llvm_metadata(`llvm.hexagon_hvx`)
def _hc_silu_rows(buf: F16Ptr, count: Int, scale: Float16):
    """`buf = silu(buf * scale)` in place, fp16 vectors."""
    var s = SIMD[DType.float16, _VEC_W](scale)
    for i in range(0, count, _VEC_W):
        var z = buf.unsafe_load[width=_VEC_W](i) * s
        buf.unsafe_store[width=_VEC_W](i, z * _sigmoid_f16(z))


@__llvm_metadata(`llvm.hexagon_hvx`)
def _hc_mix_cols(
    mixed: F16Ptr,
    up: F16Ptr,
    normed: F16Ptr,
    rows: Int,
    hc: Int,
    cols: Int,
    inv_hc: Float16,
):
    """`mixed[t] = (sum_c sigmoid(up[t, c]) * normed[t, c]) / hc` over this
    worker's `cols` columns, the streams summed in order in fp16, as the
    graph's adds run."""
    # The flat count is a multiple of `_COL_GROUP`; the last vector may run
    # `_COL_GROUP` elements into the planes' HVX padding (`_vtcm`), no further.
    for i in range(0, rows * hc * cols, _VEC_W):
        var g = _sigmoid_f16(up.unsafe_load[width=_VEC_W](i))
        up.unsafe_store[width=_VEC_W](
            i, g * normed.unsafe_load[width=_VEC_W](i)
        )
    var scale = SIMD[DType.float16, _COL_GROUP](inv_hc)
    for t in range(rows):
        for j in range(0, cols, _COL_GROUP):
            var total = SIMD[DType.float16, _COL_GROUP](0)
            for c in range(hc):
                var at = (t * hc + c) * cols + j
                var term = up.unsafe_load[width=_COL_GROUP](at)
                total = term if c == 0 else total + term
            mixed.unsafe_store[width=_COL_GROUP](t * cols + j, total * scale)


@__llvm_metadata(`llvm.hexagon_hvx`)
def _hc_mix_row_wide(
    mixed: F16Ptr,
    up: F16Ptr,
    normed: F16Ptr,
    hc: Int,
    cols: Int,
    inv_hc: Float16,
):
    """`_hc_mix_cols` for one token at full vector width. A half-vector
    `tanh` is scalarized (1.5 s for 4096 tokens)."""
    var scale = SIMD[DType.float16, _VEC_W](inv_hc)
    for j in range(0, cols, _VEC_W):
        var total = SIMD[DType.float16, _VEC_W](0)
        for c in range(hc):
            var at = c * cols + j
            var g = _sigmoid_f16(up.unsafe_load[width=_VEC_W](at))
            var term = g * normed.unsafe_load[width=_VEC_W](at)
            total = term if c == 0 else total + term
        mixed.unsafe_store[width=_VEC_W](j, total * scale)


@__llvm_metadata(`llvm.hexagon_hvx`)
def _hc_write_cols(
    out_v: F16Ptr,
    hs_v: F16Ptr,
    y_v: F16Ptr,
    gains: F16Ptr,
    rows: Int,
    hc: Int,
    cols: Int,
):
    """`out[t, c] = hs[t, c] + y[t] * gains[t, c]` in fp16 over this
    worker's columns; `hs_v` and `out_v` are `[rows * hc, cols]`."""
    for t in range(rows):
        for c in range(hc):
            var g = SIMD[DType.float16, _COL_GROUP](
                gains.unsafe_offset(t * hc + c)[]
            )
            var at = (t * hc + c) * cols
            for j in range(0, cols, _COL_GROUP):
                out_v.unsafe_store[width=_COL_GROUP](
                    at + j,
                    hs_v.unsafe_load[width=_COL_GROUP](at + j)
                    + y_v.unsafe_load[width=_COL_GROUP](t * cols + j) * g,
                )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _hc_inject_dots(
    dots: F16Ptr, normed: F16Ptr, w_inject: F16Ptr, width: Int, hc: Int
):
    """`dots[j] = fp16(normed . w_inject[j])` for `j < hc`, fp32 accumulation
    as the fp16 GEMV does."""
    for j in range(hc):
        var wj = w_inject.unsafe_offset(j * width)
        var acc = SIMD[DType.float32, _VEC_W](0)
        for k in range(0, width, _VEC_W):
            acc = fmac_sf_hf[DType.float16, _VEC_W](
                acc,
                normed.unsafe_load[width=_VEC_W](k),
                wj.unsafe_load[width=_VEC_W](k),
            )
        dots.unsafe_offset(j)[] = reduce_add(acc)[0].cast[DType.float16]()


@always_inline
def _gains(gains: F16Ptr, count: Int, inv_hc: Float16):
    """`gains[i] = 2 * sigmoid(gains[i] / hc)`, the write's injection weight
    from the inject dots."""
    for i in range(count):
        var z = Float32(gains.unsafe_offset(i)[] * inv_hc)
        gains.unsafe_offset(i)[] = (
            Float16(2.0) * _sigmoid_f32(z).cast[DType.float16]()
        )


@always_inline
def _gemv_rows[
    num_cores: Int, max_rows: Int
](c: F16Ptr, a: F16Ptr, w: F16Ptr, rows: Int, K: Int, N: Int):
    """`c[rows, N] = a[rows, K] @ w[N, K]^T` through the fp16 GEMV the separate
    ops' `mo.matmul` takes at these row counts: `gemv_kernel` for one row,
    `gemv_batched_kernel` for a few."""
    if rows == 1:
        gemv_kernel[num_cores](c, a, w, K, N)
    else:
        comptime for m in range(2, max_rows + 1):
            if rows == m:
                gemv_batched_kernel[num_cores, M=m](c, a, w, K, N)
    _syncht()


comptime AR_EMU: Bool = get_defined_int["QWEN4_EXP_CHAIN_AR", 0]() == 1
"""`-D QWEN4_EXP_CHAIN_AR=1`: measurement builds only."""
comptime AR_EMU_A_US: Int = get_defined_int["QWEN4_EXP_CHAIN_AR_A_US", 75]()
"""Emulated mixer allreduce time in microseconds; set with
`-D QWEN4_EXP_CHAIN_AR_A_US`."""
comptime AR_EMU_B_US: Int = get_defined_int["QWEN4_EXP_CHAIN_AR_B_US", 82]()
"""Emulated MoE allreduce time in microseconds; set with
`-D QWEN4_EXP_CHAIN_AR_B_US`."""


@always_inline
def _ar_emulated_spin[us: Int]():
    """Busy-waits `us` microseconds on the 19.2 MHz UTIMER (no memory access,
    so it is safe on any thread)."""
    var start = _read_utimer()
    var ticks = UInt64(us * 192 // 10)
    while _read_utimer() - start < ticks:
        pass


# AI200 check: 14 rows is the AI100 break-even (67 us per extra phase at about
# 5.6 GB/s per SoC); re-derive it from the AI200 link before relying on it.
comptime AR_RS_MIN_ROWS: Int = 14
"""Rows from which the exchange is `qshmem_allreduce_rs_body` (reduce-scatter
plus allgather, 2/n of the put's wire bytes in two phases); below, it puts."""
comptime AR_RS_MIN_BYTES: Int = AR_RS_MIN_ROWS * _HIDDEN * 2


@inline(.never)
def _allreduce_exchange[
    emu_b: Bool
](partial: F16Ptr, nbytes: Int, data: U8Ptr, tcm: U8Ptr, signals: U32Ptr):
    """Core 0's HVX threads stage, put and wait for the peers' READY."""
    if (
        Int(npu_core_idx()) == 0
        and Int(npu_thread_idx()) < _AR_NUM_COMPUTE_THREADS
    ):
        comptime if AR_EMU:
            _ar_emulated_spin[AR_EMU_B_US if emu_b else AR_EMU_A_US]()
        else:
            if nbytes >= AR_RS_MIN_BYTES:
                qshmem_allreduce_rs_body[.float16](
                    partial, partial, data, tcm, signals, UInt32(nbytes)
                )
            else:
                qshmem_allreduce_put_body[.float16, local_reduce=False](
                    partial, partial, data, tcm, signals, UInt32(nbytes)
                )


@inline(.always)
def _allreduce_sum_piece(piece: F16Ptr, nbytes: Int, data: U8Ptr):
    """Every core's HVX threads finish `piece` after the exchange; the put
    path's slice sum uses each core's low VTCM (no stage is live there)."""
    if nbytes >= AR_RS_MIN_BYTES:
        qshmem_allreduce_rs_gather[.float16](piece, data, UInt32(nbytes))
    else:
        qshmem_allreduce_reduce_slice[.float16](
            piece,
            data,
            qshim_get_base_vtcm_addr().unsafe_origin_cast[MutUnsafeAnyOrigin](),
            UInt32(nbytes),
        )


@inline(.always)
def _allreduce_last_piece(nbytes: Int) -> Int:
    """Byte offset of the last `ALLREDUCE_CHUNK_BYTES` piece of `nbytes`."""
    return (nbytes - 1) // ALLREDUCE_CHUNK_BYTES * ALLREDUCE_CHUNK_BYTES


@inline(.always)
def qwen4_exp_allreduce_begin[
    num_cores: Int, stamp_base: Int = -1, emu_b: Bool = False
](
    partial: F16Ptr,
    nbytes: Int,
    n_ranks: Int,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """The first barrier, then core 0's exchange of the last piece (earlier
    pieces are exchanged and summed here). End it with
    `qwen4_exp_allreduce_end`; only DMA threads may work in between."""
    if n_ranks > 1:
        global_barrier[num_cores]()
        comptime if stamp_base >= 0:
            glm53_stamp(stamp_base)
        var last = _allreduce_last_piece(nbytes)
        comptime if not AR_EMU:
            for off in range(0, last, ALLREDUCE_CHUNK_BYTES):
                var piece = partial.unsafe_offset(off // 2)
                _allreduce_exchange[emu_b](
                    piece, ALLREDUCE_CHUNK_BYTES, data, tcm, signals
                )
                global_barrier[num_cores]()
                _allreduce_sum_piece(piece, ALLREDUCE_CHUNK_BYTES, data)
                global_barrier[num_cores]()
        _allreduce_exchange[emu_b](
            partial.unsafe_offset(last // 2), nbytes - last, data, tcm, signals
        )
        comptime if stamp_base >= 0:
            glm53_stamp(stamp_base + 1)


@inline(.always)
def qwen4_exp_allreduce_end[
    num_cores: Int, stamp_base: Int = -1
](partial: F16Ptr, nbytes: Int, n_ranks: Int, data: U8Ptr):
    """A global barrier (the exchange is over), the last piece's sum sliced
    over every core's HVX threads, and the barrier that publishes it."""
    if n_ranks > 1:
        comptime if not AR_EMU:
            global_barrier[num_cores]()
            var last = _allreduce_last_piece(nbytes)
            _allreduce_sum_piece(
                partial.unsafe_offset(last // 2), nbytes - last, data
            )
        allreduce_end[num_cores, stamp_base](n_ranks)


@inline(.always)
def qwen4_exp_allreduce_phase[
    num_cores: Int, stamp_base: Int = -1, emu_b: Bool = False
](
    partial: F16Ptr,
    nbytes: Int,
    n_ranks: Int,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """Sums `partial` over the ranks in place: `qwen4_exp_allreduce_begin`
    then `qwen4_exp_allreduce_end`. Same stamps as `allreduce_phase`."""
    qwen4_exp_allreduce_begin[num_cores, stamp_base, emu_b](
        partial, nbytes, n_ranks, data, tcm, signals
    )
    qwen4_exp_allreduce_end[num_cores, stamp_base](
        partial, nbytes, n_ranks, data
    )


@always_inline
def _x_slot() -> F16Ptr:
    """This core's `X_SLOT`: the decode GEMVs' shared activation rows."""
    return resident_slot[Float16, X_SLOT]().unsafe_origin_cast[
        MutUnsafeAnyOrigin
    ]()


@always_inline
def _normed_slot() -> F16Ptr:
    """This core's `NORMED_SLOT`: the decode read's normed stack
    `[rows * hc, hidden]`, live from the norm phase to the UP + mix phase."""
    return resident_slot[Float16, NORMED_SLOT]().unsafe_origin_cast[
        MutUnsafeAnyOrigin
    ]()


@always_inline
def _down_slot_bytes[slot: Int]() -> Int:
    comptime assert (
        slot == HCB_DOWN_SLOT or slot == NEXT_HCA_DOWN_SLOT
    ), "not a W_down slot"
    comptime if slot == HCB_DOWN_SLOT:
        return HCB_DOWN_SLOT_BYTES
    else:
        return NEXT_HCA_DOWN_SLOT_BYTES


@always_inline
def _down_slot[slot: Int]() -> F16Ptr:
    """This core's `W_down` slot at `slot` (`HCB_DOWN_SLOT`, or
    `NEXT_HCA_DOWN_SLOT` for the next layer's site A)."""
    _ = _down_slot_bytes[slot]()
    return resident_slot[Float16, slot]().unsafe_origin_cast[
        MutUnsafeAnyOrigin
    ]()


@always_inline
def hc_down_core_rows[num_cores: Int](lowrank: Int) -> Tuple[Int, Int]:
    """This core's rows `[lo, hi)` of `W_down [lowrank, hc * hidden]` as the
    fp16 GEMV deals them (`gemv_impl`: `ceildiv(N, live cores)` rows per
    core, in core order); empty on a core past the last row."""
    var live = min(num_cores, Int(npu_num_cores()))
    var per = ceildiv(lowrank, live)
    var lo = min(Int(npu_core_idx()) * per, lowrank)
    return (lo, min(lo + per, lowrank))


@always_inline
def hc_down_resident_fits[
    num_cores: Int, slot: Int = HCB_DOWN_SLOT
](lowrank: Int, width: Int) -> Bool:
    """Whether one core's `W_down` rows fit the slot. Every core computes
    the same answer (it depends on the live core count only), so the
    prefetch and the DOWN GEMV agree on which path runs."""
    var live = min(num_cores, Int(npu_num_cores()))
    return ceildiv(lowrank, live) * width * 2 <= _down_slot_bytes[slot]()


@inline(.never)
def hc_down_prefetch_begin[
    num_cores: Int, slot: Int = HCB_DOWN_SLOT
](w_down: F16Ptr, lowrank: Int, width: Int) -> UInt32:
    """Starts the DMA of this core's rows of an fp16 `W_down` into its own slot
    at `slot` (VTCM is per core: every core stages its own rows), on the DMA
    thread, which the allreduces."""
    if Int(npu_thread_idx()) != dma_thread_id():
        return 0
    if not hc_down_resident_fits[num_cores, slot](lowrank, width):
        return 0
    var span = hc_down_core_rows[num_cores](lowrank)
    if span[1] <= span[0]:
        return 0
    return DMAOps.submit_linear_copy(
        UInt32(dma_thread_id()),
        w_down.unsafe_offset(span[0] * width).unsafe_bitcast[UInt8](),
        (span[1] - span[0]) * width * 2,
        _down_slot[slot]().unsafe_bitcast[UInt8](),
        0,
    )


@inline(.never)
def hc_down_prefetch_wait[
    num_cores: Int, slot: Int = HCB_DOWN_SLOT
](handle: UInt32, lowrank: Int, width: Int):
    """Waits for `hc_down_prefetch_begin`'s DMA on the thread that issued it
    (the DMA thread of a core with rows, when the slice fits); every other
    thread returns at once."""
    if Int(npu_thread_idx()) != dma_thread_id():
        return
    if not hc_down_resident_fits[num_cores, slot](lowrank, width):
        return
    var span = hc_down_core_rows[num_cores](lowrank)
    if span[1] <= span[0]:
        return
    _ = DMAOps.wait(handle)


@always_inline
def _gemv_rows_resident[
    num_cores: Int, max_rows: Int
](c: F16Ptr, a_vtcm: F16Ptr, b_vtcm: F16Ptr, rows: Int, K: Int, N: Int):
    """`_gemv_rows_prestaged` with this core's rows of `w` already in its VTCM
    at `b_vtcm` (`hc_down_core_rows`): no weight DMA. Bit for bit the DDR
    path's output."""
    if rows == 1:
        gemv_prestaged_kernel[num_cores, b_resident=True](
            c, a_vtcm, b_vtcm, K, N, 0, 0
        )
    else:
        comptime for m in range(2, max_rows + 1):
            if rows == m:
                gemv_batched_prestaged_kernel[num_cores, M=m, b_resident=True](
                    c, a_vtcm, b_vtcm, K, N, 0, 0
                )
    _syncht()


@inline(.never)
def _stage_x[max_rows: Int](x: F16Ptr, rows: Int, hidden: Int):
    """Copies the decode activation `x[rows, hidden]` into this core's `X_SLOT`
    once, for every projection GEMV on it (`_gemv_rows_prestaged`) instead of
    one A DMA and one `core_barrier` per GEMV."""
    comptime assert (
        max_rows <= RESIDENT_MAX_ROWS
    ), "X_SLOT holds RESIDENT_MAX_ROWS rows"
    var tid = Int(npu_thread_idx())
    if tid >= num_hvx_threads():
        return
    if tid == 0:
        debug_assert(rows * hidden * 2 <= X_SLOT_BYTES, "x does not fit X_SLOT")
        var h = DMAOps.submit_linear_copy(
            UInt32(0),
            x.unsafe_bitcast[UInt8](),
            rows * hidden * 2,
            _x_slot().unsafe_bitcast[UInt8](),
            0,
        )
        _ = DMAOps.wait(h)
    sync_hvx_threads(UInt32(tid))


@always_inline
def _gemv_rows_prestaged[
    num_cores: Int, max_rows: Int
](
    c: F16Ptr,
    a_vtcm: F16Ptr,
    w: F16Ptr,
    rows: Int,
    K: Int,
    N: Int,
    core_lo: Int = 0,
    core_cnt: Int = 0,
):
    """`_gemv_rows` with `a_vtcm[rows, K]` already in this core's VTCM
    (`_stage_x`): no A DMA and no barrier inside, so consecutive calls on the
    same rows need no `core_barrier`."""
    assert_below_resident(gemv_vtcm_bytes(K, 8))
    if rows == 1:
        gemv_prestaged_kernel[num_cores](c, a_vtcm, w, K, N, core_lo, core_cnt)
    else:
        comptime for m in range(2, max_rows + 1):
            if rows == m:
                gemv_batched_prestaged_kernel[num_cores, M=m](
                    c, a_vtcm, w, K, N, core_lo, core_cnt
                )
    _syncht()


@always_inline
def _gemv_pair_prestaged[
    num_cores: Int, max_rows: Int
](
    c0: F16Ptr,
    w0: F16Ptr,
    c1: F16Ptr,
    w1: F16Ptr,
    a_vtcm: F16Ptr,
    rows: Int,
    K: Int,
    N: Int,
):
    """Two GEMVs of `N` rows each on the same staged rows, side by side: `w0`
    over the lower half of the live cores, `w1` over the upper half."""
    var live = min(num_cores, Int(npu_num_cores()))
    var half = live // 2
    if half == 0:
        _gemv_rows_prestaged[num_cores, max_rows](c0, a_vtcm, w0, rows, K, N)
        _gemv_rows_prestaged[num_cores, max_rows](c1, a_vtcm, w1, rows, K, N)
        return
    _gemv_rows_prestaged[num_cores, max_rows](
        c0, a_vtcm, w0, rows, K, N, 0, half
    )
    _gemv_rows_prestaged[num_cores, max_rows](
        c1, a_vtcm, w1, rows, K, N, half, live - half
    )


@always_inline
def _gemv_mxfp6_rows[
    num_cores: Int, max_rows: Int
](c: F16Ptr, a: F16Ptr, w: U8Ptr, rows: Int, K: Int, N: Int):
    """`_gemv_rows` over an MXFP6 grid `w`: the decode GEMVs `matmul.mxfp6`
    takes (`gemv_mxfp6_kernel` for one row, `gemv_mxfp6_batched_kernel` for a
    few, at the dispatch's `MXFP6_GEMV_WIN_CHUNKS` window)."""
    if rows == 1:
        gemv_mxfp6_kernel[
            num_cores=num_cores, win_chunks=MXFP6_GEMV_WIN_CHUNKS
        ](c, a, w, K, N)
    else:
        comptime for m in range(2, max_rows + 1):
            if rows == m:
                gemv_mxfp6_batched_kernel[
                    num_cores=num_cores, M=m, win_chunks=MXFP6_GEMV_WIN_CHUNKS
                ](c, a, w, K, N)
    _syncht()


comptime WF_DENSE_MX8: Int = 1
"""`w_fmt` bit 0: the dense linears (site down/up, GDN qkv/z/out, QSA
q/k/v/o/idx) are MXFP8 grids."""

comptime WF_EXPERT_MX4: Int = 2
"""`w_fmt` bit 1: the routed experts are MXFP4 grids (the `w_e` arm)."""

comptime WF_SHARED_MX8: Int = 4
"""`w_fmt` bit 2: the shared expert is MXFP8 grids."""

comptime MX8_CHUNK_BYTES: Int = _w_chunk_bytes[FFN_W_MXFP8]
"""Bytes of one MXFP8 chunk (a 32-row tile by 128 columns): 4,224."""


@always_inline
def mx8_grid_bytes(rows: Int, k: Int) -> Int:
    """Bytes of the MXFP8 chunk grid of a `[rows, k]` weight: `ceildiv(rows,
    32)` tiles of `ceildiv(k, 128)` chunks, `MX8_CHUNK_BYTES` each."""
    return ceildiv(rows, _TILE_ROWS) * ceildiv(k, _CHUNK_K) * MX8_CHUNK_BYTES


comptime LOOP_MXFP8_WIN_CHUNKS: Int = min(
    168, DRAGONFLY_VTCM_BYTES // 16 // (4 * 2 * 4224)
)
"""Chunks per weight DMA of the loop's MXFP8 GEMVs, from the target's VTCM size:
the 4 compute threads' double-buffered windows (`4 * 2 * win * 4,224 B`) take
at most `DRAGONFLY_VTCM_BYTES / 16`."""


def check_mx8_grid(
    name: StaticString,
    what: StaticString,
    dim0: Int,
    dim1: Int,
    n: Int,
    k: Int,
) raises:
    """Raises unless `[dim0, dim1]` is the per-device MXFP8 grid of a `[n, k]`
    weight (`n` output rows, `k` reduction columns) as `gemv_mxfp8_kernel`
    and `gemm_mxfp8_stage` read it."""
    if (
        dim0 != ceildiv(n, _TILE_ROWS)
        or dim1 != ceildiv(k, _CHUNK_K) * MX8_CHUNK_BYTES
    ):
        raise Error(
            name,
            ": ",
            what,
            " must be the MXFP8 grid [",
            ceildiv(n, _TILE_ROWS),
            ", ",
            ceildiv(k, _CHUNK_K) * MX8_CHUNK_BYTES,
            "] uint8 of [",
            n,
            ", ",
            k,
            "], got [",
            dim0,
            ", ",
            dim1,
            "]",
        )


@always_inline
def _gemv_mxfp8_rows[
    num_cores: Int, max_rows: Int
](c: F16Ptr, a: F16Ptr, w: U8Ptr, rows: Int, K: Int, N: Int):
    """`_gemv_rows` over an MXFP8 grid `w` (the whole-weight grid of the per-
    layer `dense_*` copy, `w_fmt` bit 0): GLM's `gemv_mxfp8_kernel` for one
    row, `gemv_mxfp8_batched_kernel` for a few."""
    assert_below_resident(
        gemv_mxfp8_vtcm_bytes[LOOP_MXFP8_WIN_CHUNKS](K, max_rows)
    )
    if rows == 1:
        gemv_mxfp8_kernel[num_cores, LOOP_MXFP8_WIN_CHUNKS](c, a, w, K, N)
    else:
        comptime for m in range(2, max_rows + 1):
            if rows == m:
                gemv_mxfp8_batched_kernel[num_cores, m, LOOP_MXFP8_WIN_CHUNKS](
                    c, a, w, K, N
                )
    _syncht()


@inline(.never)
def gemm_mxfp6_stage[
    num_cores: Int
](c: F16Ptr, a: F16Ptr, w: U8Ptr, M: Int, K: Int, N: Int):
    """`c[M, N] = a[M, K] @ dequant(w)^T` for an MXFP6 fixed grid `w`
    (`matmul.mxfp6`'s operand) on the HMX tile backend over every core."""
    comptime HMX_M: Int = 32
    var M_pad = ceildiv(M, HMX_M) * HMX_M
    var N_pad = ceildiv(N, HMX_M) * HMX_M
    var K_pad = ceildiv(K, HMX_M) * HMX_M
    var p = get_matmul_params_generic[.float16, mxfp6_fixed_grid=True](
        M_pad, N_pad, K_pad
    )
    var thread_id = UInt32(npu_thread_idx())
    DragonflyMatmulUniversal[
        .float16,
        True,  # b_transposed
        False,  # b_packed
        False,  # b_auto_prepack
        True,  # b_mxfp6: caller-supplied MXFP6-compressed tile grid
        True,  # b_mxfp6_fixed_grid: the checkpoint's fixed grid
    ].run(
        a.unsafe_bitcast[UInt8](),
        w,
        U8Ptr.unsafe_dangling(),
        M,
        K,
        N,
        M_pad,
        K_pad,
        N_pad,
        p.MC,
        p.KC,
        p.NC,
        min(num_cores, Int(npu_num_cores())),
        0,
        Int(npu_core_idx()),
        thread_id,
        thread_id == UInt32(hmx_thread_id()),
        plain_store(c, M, N),
    )


# --------------------------------------------------------------------------
# Decode phases (rows <= max_rows).


@inline(.never)
def _hc_norm_phase[
    num_cores: Int
](
    normed: F16Ptr,
    hs: F16Ptr,
    w_norm: F16Ptr,
    rows: Int,
    hidden: Int,
    hc: Int,
    eps: Float32,
):
    """Read stage 1: every stream of every row through `GroupedRMSNorm`, `[rows
    * hc]` rows of `hidden` dealt over the workers."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var effective_num_cores = min(num_cores, Int(npu_num_cores()))
    var workers = effective_num_cores * NUM_COMPUTE_THREADS
    var row_bytes = _vtcm(hidden * 2)
    var vtcm = VTCMAllocator()
    var mine = vtcm.alloc(NUM_COMPUTE_THREADS * 3 * row_bytes).unsafe_offset(
        tid * 3 * row_bytes
    )
    var x = mine.unsafe_bitcast[Float16]()
    var w = mine.unsafe_offset(row_bytes).unsafe_bitcast[Float16]()
    var o = mine.unsafe_offset(2 * row_bytes).unsafe_bitcast[Float16]()
    var first = Int(npu_core_idx()) + effective_num_cores * tid
    for r in range(first, rows * hc, workers):
        _ = DMAOps.submit_linear(
            UInt32(tid),
            hs.unsafe_offset(r * hidden).unsafe_bitcast[UInt8](),
            UInt32(hidden * 2),
            x.unsafe_bitcast[UInt8](),
            False,
            0,
        )
        var h_w = DMAOps.submit_linear(
            UInt32(tid),
            w_norm.unsafe_offset((r % hc) * hidden).unsafe_bitcast[UInt8](),
            UInt32(hidden * 2),
            w.unsafe_bitcast[UInt8](),
            True,
            1,
        )
        _ = DMAOps.wait(h_w)
        _hc_norm_row(o, x, w, hidden, eps)
        _ = DMAOps.wait(
            DMAOps.submit_linear(
                UInt32(tid),
                o.unsafe_bitcast[UInt8](),
                UInt32(hidden * 2),
                normed.unsafe_offset(r * hidden).unsafe_bitcast[UInt8](),
                True,
                0,
            )
        )


@inline(.never)
def _hc_gemv_phase[
    num_cores: Int, max_rows: Int, mxfp6: Bool
](
    mix_down: F16Ptr,
    inject: F16Ptr,
    normed: F16Ptr,
    w_mix_down: U8Ptr,
    w_inject: F16Ptr,
    rows: Int,
    width: Int,
    lowrank: Int,
    hc: Int,
):
    """Read stage 2: the low-rank and injection GEMVs on the normed stack,
    a core barrier between the two (each restages the stack in VTCM).
    `w_mix_down` is fp16 or, with `mxfp6`, the MXFP6 grid."""
    comptime if mxfp6:
        _gemv_mxfp6_rows[num_cores, max_rows](
            mix_down, normed, w_mix_down, rows, width, lowrank
        )
    else:
        _gemv_rows[num_cores, max_rows](
            mix_down,
            normed,
            w_mix_down.unsafe_bitcast[Float16](),
            rows,
            width,
            lowrank,
        )
    core_barrier()
    _gemv_rows[num_cores, max_rows](inject, normed, w_inject, rows, width, hc)


@inline(.never)
def _hc_lowrank_phase(
    lowrank: F16Ptr, mix_down: F16Ptr, rows: Int, width: Int, hc: Int
):
    """Read stage 3 on core 0: `silu(mix_down / hc)` in fp16, `width` a
    whole number of vectors; `lowrank` may be `mix_down`. Thread 0 only."""
    if Int(npu_core_idx()) != 0 or Int(npu_thread_idx()) != 0:
        return
    var vtcm = VTCMAllocator()
    var buf = vtcm.alloc(_vtcm(rows * width * 2)).unsafe_bitcast[Float16]()
    _ = DMAOps.wait(
        DMAOps.submit_linear(
            UInt32(0),
            mix_down.unsafe_bitcast[UInt8](),
            UInt32(rows * width * 2),
            buf.unsafe_bitcast[UInt8](),
            True,
            0,
        )
    )
    _hc_silu_rows(buf, rows * width, Float16(1.0) / Float16(hc))
    _ = DMAOps.wait(
        DMAOps.submit_linear(
            UInt32(0),
            buf.unsafe_bitcast[UInt8](),
            UInt32(rows * width * 2),
            lowrank.unsafe_bitcast[UInt8](),
            True,
            0,
        )
    )


@inline(.never)
def _hc_up_phase[
    num_cores: Int, max_rows: Int, mxfp6: Bool
](
    mix_up: F16Ptr,
    lowrank: F16Ptr,
    w_mix_up: U8Ptr,
    rows: Int,
    lowrank_dim: Int,
    width: Int,
):
    """Read stage 4: the gate GEMV back to the stack's width (`w_mix_up`
    fp16 or, with `mxfp6`, the MXFP6 grid)."""
    comptime if mxfp6:
        _gemv_mxfp6_rows[num_cores, max_rows](
            mix_up, lowrank, w_mix_up, rows, lowrank_dim, width
        )
    else:
        _gemv_rows[num_cores, max_rows](
            mix_up,
            lowrank,
            w_mix_up.unsafe_bitcast[Float16](),
            rows,
            lowrank_dim,
            width,
        )


@inline(.never)
def _hc_mix_phase[
    num_cores: Int
](
    mixed: F16Ptr,
    mix_up: F16Ptr,
    normed: F16Ptr,
    rows: Int,
    hidden: Int,
    hc: Int,
):
    """Read stage 5: the gated stream mean into `mixed [rows, hidden]`,
    workers over runs of `_COL_GROUP` columns. HVX threads only."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var effective_num_cores = min(num_cores, Int(npu_num_cores()))
    var workers = effective_num_cores * NUM_COMPUTE_THREADS
    var groups = split_range(
        Int(npu_core_idx()) + effective_num_cores * tid,
        hidden // _COL_GROUP,
        workers,
    )
    var col0 = groups[0] * _COL_GROUP
    var cols = (groups[1] - groups[0]) * _COL_GROUP
    if cols <= 0:
        return
    var max_cols = ceildiv(hidden // _COL_GROUP, workers) * _COL_GROUP
    var plane = _vtcm(rows * hc * max_cols * 2)
    var per_thread = 2 * plane + _vtcm(rows * max_cols * 2)
    var vtcm = VTCMAllocator()
    var mine = vtcm.alloc(NUM_COMPUTE_THREADS * per_thread).unsafe_offset(
        tid * per_thread
    )
    var u_v = mine.unsafe_bitcast[Float16]()
    var n_v = mine.unsafe_offset(plane).unsafe_bitcast[Float16]()
    var m_v = mine.unsafe_offset(2 * plane).unsafe_bitcast[Float16]()
    _ = DMAOps.submit_2d_unsafe(
        UInt32(tid),
        mix_up.unsafe_offset(col0).unsafe_bitcast[UInt8](),
        u_v.unsafe_bitcast[UInt8](),
        UInt32(rows * hc),
        UInt32(cols * 2),
        UInt32(cols * 2),
        UInt32(hidden * 2),
        False,
        0,
    )
    var h_n = DMAOps.submit_2d_unsafe(
        UInt32(tid),
        normed.unsafe_offset(col0).unsafe_bitcast[UInt8](),
        n_v.unsafe_bitcast[UInt8](),
        UInt32(rows * hc),
        UInt32(cols * 2),
        UInt32(cols * 2),
        UInt32(hidden * 2),
        True,
        1,
    )
    _ = DMAOps.wait(h_n)
    _hc_mix_cols(m_v, u_v, n_v, rows, hc, cols, Float16(1.0) / Float16(hc))
    _ = DMAOps.wait(
        DMAOps.submit_2d_unsafe(
            UInt32(tid),
            m_v.unsafe_bitcast[UInt8](),
            mixed.unsafe_offset(col0).unsafe_bitcast[UInt8](),
            UInt32(rows),
            UInt32(cols * 2),
            UInt32(hidden * 2),
            UInt32(cols * 2),
            True,
            0,
        )
    )


@inline(.never)
def _hc_write_rows_phase[
    num_cores: Int
](
    out_hs: F16Ptr,
    hs: F16Ptr,
    y: F16Ptr,
    inject: F16Ptr,
    rows: Int,
    hidden: Int,
    hc: Int,
):
    """Decode write: workers take contiguous runs of whole stream rows, so
    each worker does one linear load of `hs`, `y` and `inject` and one
    linear store. The per-thread stride is fixed at `HC_WRITE_MAX_ROWS`
    rows (back-to-back calls with no barrier must not share buffers).
    HVX threads only."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var effective_num_cores = min(num_cores, Int(npu_num_cores()))
    var workers = effective_num_cores * NUM_COMPUTE_THREADS
    var run = split_range(
        Int(npu_core_idx()) + effective_num_cores * tid, rows * hc, workers
    )
    var s0 = run[0]
    var n = run[1] - run[0]
    if n <= 0:
        return
    var max_n = ceildiv(HC_WRITE_MAX_ROWS * hc, workers)
    var hs_bytes = _vtcm(max_n * hidden * 2)
    var y_bytes = _vtcm((ceildiv(max_n, hc) + 1) * hidden * 2)
    var stride = hs_bytes + y_bytes + _vtcm(HC_WRITE_MAX_ROWS * hc * 2)
    var vtcm = VTCMAllocator()
    var mine = vtcm.alloc(NUM_COMPUTE_THREADS * stride).unsafe_offset(
        tid * stride
    )
    var hs_v = mine.unsafe_bitcast[Float16]()
    var y_v = mine.unsafe_offset(hs_bytes).unsafe_bitcast[Float16]()
    var gains = mine.unsafe_offset(hs_bytes + y_bytes).unsafe_bitcast[Float16]()
    var t0 = s0 // hc
    var ny = (s0 + n - 1) // hc - t0 + 1
    # A run can pass one descriptor's 64 KiB at low core counts.
    _ = DMAOps.submit_linear_copy(
        UInt32(tid),
        hs.unsafe_offset(s0 * hidden).unsafe_bitcast[UInt8](),
        n * hidden * 2,
        hs_v.unsafe_bitcast[UInt8](),
        0,
        requires_handle=False,
    )
    _ = DMAOps.submit_linear_copy(
        UInt32(tid),
        y.unsafe_offset(t0 * hidden).unsafe_bitcast[UInt8](),
        ny * hidden * 2,
        y_v.unsafe_bitcast[UInt8](),
        0,
        requires_handle=False,
    )
    var h_g = DMAOps.submit_linear(
        UInt32(tid),
        inject.unsafe_bitcast[UInt8](),
        UInt32(rows * hc * 2),
        gains.unsafe_bitcast[UInt8](),
        True,
        1,
    )
    _ = DMAOps.wait(h_g)
    _gains(gains.unsafe_offset(s0), n, Float16(1.0) / Float16(hc))
    for i in range(n):
        var g = SIMD[DType.float16, _COL_GROUP](gains.unsafe_offset(s0 + i)[])
        var yr = ((s0 + i) // hc - t0) * hidden
        for j in range(0, hidden, _COL_GROUP):
            hs_v.unsafe_store[width=_COL_GROUP](
                i * hidden + j,
                hs_v.unsafe_load[width=_COL_GROUP](i * hidden + j)
                + y_v.unsafe_load[width=_COL_GROUP](yr + j) * g,
            )
    _ = DMAOps.wait(
        DMAOps.submit_linear_copy(
            UInt32(tid),
            hs_v.unsafe_bitcast[UInt8](),
            n * hidden * 2,
            out_hs.unsafe_offset(s0 * hidden).unsafe_bitcast[UInt8](),
            0,
        )
    )


# --------------------------------------------------------------------------
# Fused decode phases (`DRAGONFLY_HC_READ_FUSED`): the normed stack lives in each
# core's `NORMED_SLOT`, so only the DOWN GEMV's output crosses cores.


@inline(.never)
def _hc_norm_local_phase[
    num_cores: Int
](
    inject: F16Ptr,
    hs: F16Ptr,
    w_norm: F16Ptr,
    w_inject: F16Ptr,
    rows: Int,
    hidden: Int,
    hc: Int,
    eps: Float32,
):
    """Fused read stage 1, core-local: this core's HVX threads normalize all
    `rows * hc` streams into its `NORMED_SLOT` (every core holds the whole
    stack, so nothing is written to DDR and no global barrier follows)."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var width = hc * hidden
    debug_assert(
        rows * width * 2 <= NORMED_SLOT_BYTES,
        "the stack does not fit NORMED_SLOT",
    )
    var slot = _normed_slot()
    var row_bytes = _vtcm(hidden * 2)
    var vtcm = VTCMAllocator()
    var mine = vtcm.alloc(NUM_COMPUTE_THREADS * 2 * row_bytes).unsafe_offset(
        tid * 2 * row_bytes
    )
    var x = mine.unsafe_bitcast[Float16]()
    var w = mine.unsafe_offset(row_bytes).unsafe_bitcast[Float16]()
    for r in range(tid, rows * hc, NUM_COMPUTE_THREADS):
        _ = DMAOps.submit_linear(
            UInt32(tid),
            hs.unsafe_offset(r * hidden).unsafe_bitcast[UInt8](),
            UInt32(hidden * 2),
            x.unsafe_bitcast[UInt8](),
            False,
            0,
        )
        var h_w = DMAOps.submit_linear(
            UInt32(tid),
            w_norm.unsafe_offset((r % hc) * hidden).unsafe_bitcast[UInt8](),
            UInt32(hidden * 2),
            w.unsafe_bitcast[UInt8](),
            True,
            1,
        )
        _ = DMAOps.wait(h_w)
        _hc_norm_row(slot.unsafe_offset(r * hidden), x, w, hidden, eps)
    sync_hvx_threads(UInt32(tid))
    if Int(npu_core_idx()) != 0:
        return
    var dots = vtcm.alloc(_vtcm(rows * hc * 2)).unsafe_bitcast[Float16]()
    var w_row_bytes = _vtcm(width * 2)
    var wj = (
        vtcm.alloc(NUM_COMPUTE_THREADS * w_row_bytes)
        .unsafe_offset(tid * w_row_bytes)
        .unsafe_bitcast[Float16]()
    )
    assert_below_resident(vtcm.used())
    for j in range(tid, hc, NUM_COMPUTE_THREADS):
        _ = DMAOps.wait(
            DMAOps.submit_linear(
                UInt32(tid),
                w_inject.unsafe_offset(j * width).unsafe_bitcast[UInt8](),
                UInt32(width * 2),
                wj.unsafe_bitcast[UInt8](),
                True,
                0,
            )
        )
        for t in range(rows):
            _hc_inject_dots(
                dots.unsafe_offset(t * hc + j),
                slot.unsafe_offset(t * width),
                wj,
                width,
                1,
            )
    sync_hvx_threads(UInt32(tid))
    if tid == 0:
        _ = DMAOps.wait(
            DMAOps.submit_linear(
                UInt32(0),
                dots.unsafe_bitcast[UInt8](),
                UInt32(rows * hc * 2),
                inject.unsafe_bitcast[UInt8](),
                True,
                0,
            )
        )
    # Thread 0's DMA reads `dots` from where the DOWN GEMV's ring starts.
    sync_hvx_threads(UInt32(tid))


@inline(.never)
def _hc_up_mix_phase[
    num_cores: Int
](
    mixed: F16Ptr,
    low: F16Ptr,
    w_up: F16Ptr,
    rows: Int,
    hidden: Int,
    hc: Int,
    lowrank: Int,
):
    """Fused read stage 3: the UP GEMV and the mix for this worker's columns."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var effective_num_cores = min(num_cores, Int(npu_num_cores()))
    var workers = effective_num_cores * NUM_COMPUTE_THREADS
    var groups = split_range(
        Int(npu_core_idx()) + effective_num_cores * tid,
        hidden // _COL_GROUP,
        workers,
    )
    var col0 = groups[0] * _COL_GROUP
    var cols = (groups[1] - groups[0]) * _COL_GROUP
    if cols <= 0:
        return
    debug_assert(lowrank % _VEC_W == 0, "lowrank must be whole vectors")
    var slot = _normed_slot()
    var low_bytes = _vtcm(rows * lowrank * 2)
    var wu_bytes = _vtcm(hc * _UP_COLS * lowrank * 2)
    var plane = _vtcm(rows * hc * _UP_COLS * 2)
    var per_thread = (
        low_bytes + wu_bytes + 2 * plane + _vtcm(rows * _UP_COLS * 2)
    )
    var vtcm = VTCMAllocator()
    var mine = vtcm.alloc(NUM_COMPUTE_THREADS * per_thread).unsafe_offset(
        tid * per_thread
    )
    assert_below_resident(vtcm.used())
    var low_v = mine.unsafe_bitcast[Float16]()
    var wu = mine.unsafe_offset(low_bytes).unsafe_bitcast[Float16]()
    var u_v = mine.unsafe_offset(low_bytes + wu_bytes).unsafe_bitcast[Float16]()
    var n_v = mine.unsafe_offset(low_bytes + wu_bytes + plane).unsafe_bitcast[
        Float16
    ]()
    var m_v = mine.unsafe_offset(
        low_bytes + wu_bytes + 2 * plane
    ).unsafe_bitcast[Float16]()
    _ = DMAOps.wait(
        DMAOps.submit_linear(
            UInt32(tid),
            low.unsafe_bitcast[UInt8](),
            UInt32(rows * lowrank * 2),
            low_v.unsafe_bitcast[UInt8](),
            True,
            0,
        )
    )
    _hc_silu_rows(low_v, rows * lowrank, Float16(1.0) / Float16(hc))
    var inv_hc = Float16(1.0) / Float16(hc)
    var j0 = 0
    while j0 < cols:
        var cc = min(_UP_COLS, cols - j0)
        var run = cc * lowrank
        # Stream c's run is in flight while stream c - 1's gates compute.
        var h = DMAOps.submit_linear(
            UInt32(tid),
            w_up.unsafe_offset((col0 + j0) * lowrank).unsafe_bitcast[UInt8](),
            UInt32(run * 2),
            wu.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        for c in range(hc):
            var h_next: UInt32 = 0
            if c + 1 < hc:
                h_next = DMAOps.submit_linear(
                    UInt32(tid),
                    w_up.unsafe_offset(
                        ((c + 1) * hidden + col0 + j0) * lowrank
                    ).unsafe_bitcast[UInt8](),
                    UInt32(run * 2),
                    wu.unsafe_offset((c + 1) * run).unsafe_bitcast[UInt8](),
                    True,
                    0,
                )
            _ = DMAOps.wait(h)
            h = h_next
            var wc = wu.unsafe_offset(c * run)
            for t in range(rows):
                var a = low_v.unsafe_offset(t * lowrank)
                var dst = u_v.unsafe_offset((t * hc + c) * cc)
                for j in range(cc):
                    var b = wc.unsafe_offset(j * lowrank)
                    var acc = SIMD[DType.float32, _VEC_W](0)
                    for k in range(0, lowrank, _VEC_W):
                        acc = fmac_sf_hf[DType.float16, _VEC_W](
                            acc,
                            a.unsafe_load[width=_VEC_W](k),
                            b.unsafe_load[width=_VEC_W](k),
                        )
                    dst.unsafe_offset(j)[] = reduce_add(acc)[0].cast[
                        DType.float16
                    ]()
        for r in range(rows * hc):
            var src = slot.unsafe_offset(r * hidden + col0 + j0)
            var dst = n_v.unsafe_offset(r * cc)
            for j in range(0, cc, _COL_GROUP):
                dst.unsafe_store[width=_COL_GROUP](
                    j, src.unsafe_load[width=_COL_GROUP](j)
                )
        _hc_mix_cols(m_v, u_v, n_v, rows, hc, cc, inv_hc)
        _ = DMAOps.wait(
            DMAOps.submit_2d_unsafe(
                UInt32(tid),
                m_v.unsafe_bitcast[UInt8](),
                mixed.unsafe_offset(col0 + j0).unsafe_bitcast[UInt8](),
                UInt32(rows),
                UInt32(cc * 2),
                UInt32(hidden * 2),
                UInt32(cc * 2),
                True,
                0,
            )
        )
        j0 += cc


# --------------------------------------------------------------------------
# Prefill phases (any rows; a token per iteration).


@inline(.never)
def _hc_norm_inject_rows[
    num_cores: Int
](
    normed: F16Ptr,
    inject: F16Ptr,
    hs: F16Ptr,
    w_norm: F16Ptr,
    w_inject: F16Ptr,
    rows: Int,
    hidden: Int,
    hc: Int,
    eps: Float32,
    pipe: Bool = False,
):
    """Prefill read stage 1: per token, every stream's `GroupedRMSNorm` into
    `normed`, and the `hc` inject dots of the normed stack into `inject`."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var effective_num_cores = min(num_cores, Int(npu_num_cores()))
    var workers = effective_num_cores * NUM_COMPUTE_THREADS
    var width = hc * hidden
    var stack = _vtcm(width * 2)
    var wi_bytes = _vtcm(hc * width * 2)
    var blk_bytes = _vtcm(_TOKEN_BLOCK * hc * 2)
    # `nbuf` token buffers of `x` and of `o`; one is the legacy layout.
    var nbuf = 2 if pipe else 1
    var per_thread = (2 * nbuf + 1) * stack + wi_bytes + blk_bytes
    var vtcm = VTCMAllocator()
    var mine = vtcm.alloc(NUM_COMPUTE_THREADS * per_thread).unsafe_offset(
        tid * per_thread
    )
    var x = mine.unsafe_bitcast[Float16]()
    var o = mine.unsafe_offset(nbuf * stack).unsafe_bitcast[Float16]()
    var w = mine.unsafe_offset(2 * nbuf * stack).unsafe_bitcast[Float16]()
    var wi = mine.unsafe_offset((2 * nbuf + 1) * stack).unsafe_bitcast[
        Float16
    ]()
    var blk = mine.unsafe_offset(
        (2 * nbuf + 1) * stack + wi_bytes
    ).unsafe_bitcast[Float16]()
    var first = Int(npu_core_idx()) + effective_num_cores * tid
    var nblocks = ceildiv(rows, _TOKEN_BLOCK)
    if first >= nblocks:
        return
    _ = DMAOps.submit_linear(
        UInt32(tid),
        w_norm.unsafe_bitcast[UInt8](),
        UInt32(width * 2),
        w.unsafe_bitcast[UInt8](),
        False,
        0,
    )
    var h_wi = DMAOps.submit_linear_copy(
        UInt32(tid),
        w_inject.unsafe_bitcast[UInt8](),
        hc * width * 2,
        wi.unsafe_bitcast[UInt8](),
        1,
    )
    if pipe:
        # The first token's load goes out before the weights are waited.
        var h_cur = DMAOps.submit_linear(
            UInt32(tid),
            hs.unsafe_offset(first * _TOKEN_BLOCK * width).unsafe_bitcast[
                UInt8
            ](),
            UInt32(width * 2),
            x.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        _ = DMAOps.wait(h_wi)
        var par = 0
        var st0 = False
        var st1 = False
        var h_st0: UInt32 = 0
        var h_st1: UInt32 = 0
        var blk_out = False
        var h_blk: UInt32 = 0
        var b = first
        while b < nblocks:
            var t0 = b * _TOKEN_BLOCK
            var nt = min(_TOKEN_BLOCK, rows - t0)
            if blk_out:
                _ = DMAOps.wait(h_blk)
                blk_out = False
            for i in range(_TOKEN_BLOCK * hc):
                blk.unsafe_offset(i)[] = Float16(0)
            for i in range(nt):
                # Prefetch the next token of this worker's stream into the
                # other `x` buffer (its last reader finished last iteration).
                var more = False
                var t_next = 0
                if i + 1 < nt:
                    more = True
                    t_next = t0 + i + 1
                elif b + workers < nblocks:
                    more = True
                    t_next = (b + workers) * _TOKEN_BLOCK
                var h_next: UInt32 = 0
                if more:
                    h_next = DMAOps.submit_linear(
                        UInt32(tid),
                        hs.unsafe_offset(t_next * width).unsafe_bitcast[
                            UInt8
                        ](),
                        UInt32(width * 2),
                        mine.unsafe_offset((1 - par) * stack),
                        True,
                        0,
                    )
                _ = DMAOps.wait(h_cur)
                # `o` buffer `par` is free once its store of 2 tokens ago ran.
                if par == 0 and st0:
                    _ = DMAOps.wait(h_st0)
                    st0 = False
                elif par == 1 and st1:
                    _ = DMAOps.wait(h_st1)
                    st1 = False
                var xp = mine.unsafe_offset(par * stack).unsafe_bitcast[
                    Float16
                ]()
                var op = mine.unsafe_offset(
                    (nbuf + par) * stack
                ).unsafe_bitcast[Float16]()
                for c in range(hc):
                    _hc_norm_row(
                        op.unsafe_offset(c * hidden),
                        xp.unsafe_offset(c * hidden),
                        w.unsafe_offset(c * hidden),
                        hidden,
                        eps,
                    )
                _hc_inject_dots(blk.unsafe_offset(i * hc), op, wi, width, hc)
                var h_s = DMAOps.submit_linear(
                    UInt32(tid),
                    op.unsafe_bitcast[UInt8](),
                    UInt32(width * 2),
                    normed.unsafe_offset((t0 + i) * width).unsafe_bitcast[
                        UInt8
                    ](),
                    True,
                    0,
                )
                if par == 0:
                    h_st0 = h_s
                    st0 = True
                else:
                    h_st1 = h_s
                    st1 = True
                h_cur = h_next
                par = 1 - par
            h_blk = DMAOps.submit_linear(
                UInt32(tid),
                blk.unsafe_bitcast[UInt8](),
                UInt32(_TOKEN_BLOCK * hc * 2),
                inject.unsafe_offset(t0 * hc).unsafe_bitcast[UInt8](),
                True,
                0,
            )
            blk_out = True
            b += workers
        # Every store lands before the stage's global barrier.
        if st0:
            _ = DMAOps.wait(h_st0)
        if st1:
            _ = DMAOps.wait(h_st1)
        if blk_out:
            _ = DMAOps.wait(h_blk)
        return
    _ = DMAOps.wait(h_wi)
    for b in range(first, nblocks, workers):
        var t0 = b * _TOKEN_BLOCK
        var nt = min(_TOKEN_BLOCK, rows - t0)
        for i in range(_TOKEN_BLOCK * hc):
            blk.unsafe_offset(i)[] = Float16(0)
        for i in range(nt):
            _ = DMAOps.wait(
                DMAOps.submit_linear(
                    UInt32(tid),
                    hs.unsafe_offset((t0 + i) * width).unsafe_bitcast[UInt8](),
                    UInt32(width * 2),
                    x.unsafe_bitcast[UInt8](),
                    True,
                    0,
                )
            )
            for c in range(hc):
                _hc_norm_row(
                    o.unsafe_offset(c * hidden),
                    x.unsafe_offset(c * hidden),
                    w.unsafe_offset(c * hidden),
                    hidden,
                    eps,
                )
            _hc_inject_dots(blk.unsafe_offset(i * hc), o, wi, width, hc)
            _ = DMAOps.wait(
                DMAOps.submit_linear(
                    UInt32(tid),
                    o.unsafe_bitcast[UInt8](),
                    UInt32(width * 2),
                    normed.unsafe_offset((t0 + i) * width).unsafe_bitcast[
                        UInt8
                    ](),
                    True,
                    0,
                )
            )
        _ = DMAOps.wait(
            DMAOps.submit_linear(
                UInt32(tid),
                blk.unsafe_bitcast[UInt8](),
                UInt32(_TOKEN_BLOCK * hc * 2),
                inject.unsafe_offset(t0 * hc).unsafe_bitcast[UInt8](),
                True,
                0,
            )
        )


@inline(.never)
def _hc_silu_stage[
    num_cores: Int
](buf: F16Ptr, count: Int, scale: Float16, pipe: Bool = False):
    """`buf = silu(buf * scale)` in place over `count` elements (a whole number
    of vectors), workers over runs of vectors, `_SILU_CHUNK` elements per
    transfer. HVX threads only."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var effective_num_cores = min(num_cores, Int(npu_num_cores()))
    var workers = effective_num_cores * NUM_COMPUTE_THREADS
    var run = split_range(
        Int(npu_core_idx()) + effective_num_cores * tid,
        count // _VEC_W,
        workers,
    )
    var vtcm = VTCMAllocator()
    var chunk_bytes = _SILU_CHUNK * 2
    var nbuf = 2 if pipe else 1
    var v = (
        vtcm.alloc(NUM_COMPUTE_THREADS * nbuf * chunk_bytes)
        .unsafe_offset(tid * nbuf * chunk_bytes)
        .unsafe_bitcast[Float16]()
    )
    var at = run[0] * _VEC_W
    var end = run[1] * _VEC_W
    if pipe:
        if at >= end:
            return
        var par = 0
        var n_cur = min(_SILU_CHUNK, end - at)
        var h_cur = DMAOps.submit_linear(
            UInt32(tid),
            buf.unsafe_offset(at).unsafe_bitcast[UInt8](),
            UInt32(n_cur * 2),
            v.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        var st0 = False
        var st1 = False
        var h_st0: UInt32 = 0
        var h_st1: UInt32 = 0
        while at < end:
            var at_next = at + n_cur
            var more = at_next < end
            var n_next = 0
            var h_next: UInt32 = 0
            if more:
                n_next = min(_SILU_CHUNK, end - at_next)
                # Buffer `1 - par` held the previous chunk: its store first.
                if par == 0 and st1:
                    _ = DMAOps.wait(h_st1)
                    st1 = False
                elif par == 1 and st0:
                    _ = DMAOps.wait(h_st0)
                    st0 = False
                h_next = DMAOps.submit_linear(
                    UInt32(tid),
                    buf.unsafe_offset(at_next).unsafe_bitcast[UInt8](),
                    UInt32(n_next * 2),
                    v.unsafe_offset((1 - par) * _SILU_CHUNK).unsafe_bitcast[
                        UInt8
                    ](),
                    True,
                    0,
                )
            _ = DMAOps.wait(h_cur)
            var vp = v.unsafe_offset(par * _SILU_CHUNK)
            _hc_silu_rows(vp, n_cur, scale)
            var h_s = DMAOps.submit_linear(
                UInt32(tid),
                vp.unsafe_bitcast[UInt8](),
                UInt32(n_cur * 2),
                buf.unsafe_offset(at).unsafe_bitcast[UInt8](),
                True,
                0,
            )
            if par == 0:
                h_st0 = h_s
                st0 = True
            else:
                h_st1 = h_s
                st1 = True
            h_cur = h_next
            at = at_next
            n_cur = n_next
            par = 1 - par
        if st0:
            _ = DMAOps.wait(h_st0)
        if st1:
            _ = DMAOps.wait(h_st1)
        return
    while at < end:
        var n = min(_SILU_CHUNK, end - at)
        var src = buf.unsafe_offset(at).unsafe_bitcast[UInt8]()
        _ = DMAOps.wait(
            DMAOps.submit_linear(
                UInt32(tid),
                src,
                UInt32(n * 2),
                v.unsafe_bitcast[UInt8](),
                True,
                0,
            )
        )
        _hc_silu_rows(v, n, scale)
        _ = DMAOps.wait(
            DMAOps.submit_linear(
                UInt32(tid),
                v.unsafe_bitcast[UInt8](),
                UInt32(n * 2),
                src,
                True,
                0,
            )
        )
        at += n


@inline(.never)
def _hc_mix_rows[
    num_cores: Int
](
    mixed: F16Ptr,
    up: F16Ptr,
    normed: F16Ptr,
    rows: Int,
    hidden: Int,
    hc: Int,
    pipe: Bool = False,
):
    """Prefill read stage 5: per token, the gated stream mean of the token's
    `[hc, hidden]` planes into `mixed [rows, hidden]`. HVX threads only."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var effective_num_cores = min(num_cores, Int(npu_num_cores()))
    var workers = effective_num_cores * NUM_COMPUTE_THREADS
    var width = hc * hidden
    var stack = _vtcm(width * 2)
    var set_bytes = 2 * stack + _vtcm(hidden * 2)
    var nbuf = 2 if pipe else 1
    var per_thread = nbuf * set_bytes
    var vtcm = VTCMAllocator()
    var mine = vtcm.alloc(NUM_COMPUTE_THREADS * per_thread).unsafe_offset(
        tid * per_thread
    )
    var u_v = mine.unsafe_bitcast[Float16]()
    var n_v = mine.unsafe_offset(stack).unsafe_bitcast[Float16]()
    var m_v = mine.unsafe_offset(2 * stack).unsafe_bitcast[Float16]()
    var first = Int(npu_core_idx()) + effective_num_cores * tid
    var inv_hc = Float16(1.0) / Float16(hc)
    if pipe:
        if first >= rows:
            return
        var par = 0
        var st0 = False
        var st1 = False
        var h_st0: UInt32 = 0
        var h_st1: UInt32 = 0
        _ = DMAOps.submit_linear(
            UInt32(tid),
            up.unsafe_offset(first * width).unsafe_bitcast[UInt8](),
            UInt32(width * 2),
            mine,
            False,
            0,
        )
        var h_n = DMAOps.submit_linear(
            UInt32(tid),
            normed.unsafe_offset(first * width).unsafe_bitcast[UInt8](),
            UInt32(width * 2),
            mine.unsafe_offset(stack),
            True,
            1,
        )
        var t = first
        while t < rows:
            var t_next = t + workers
            var h_n2: UInt32 = 0
            if t_next < rows:
                var nset = mine.unsafe_offset((1 - par) * set_bytes)
                _ = DMAOps.submit_linear(
                    UInt32(tid),
                    up.unsafe_offset(t_next * width).unsafe_bitcast[UInt8](),
                    UInt32(width * 2),
                    nset,
                    False,
                    0,
                )
                h_n2 = DMAOps.submit_linear(
                    UInt32(tid),
                    normed.unsafe_offset(t_next * width).unsafe_bitcast[
                        UInt8
                    ](),
                    UInt32(width * 2),
                    nset.unsafe_offset(stack),
                    True,
                    1,
                )
            _ = DMAOps.wait(h_n)
            # The `mixed` row buffer of this set is free once its store ran.
            if par == 0 and st0:
                _ = DMAOps.wait(h_st0)
                st0 = False
            elif par == 1 and st1:
                _ = DMAOps.wait(h_st1)
                st1 = False
            var cur = mine.unsafe_offset(par * set_bytes)
            var m_cur = cur.unsafe_offset(2 * stack).unsafe_bitcast[Float16]()
            _hc_mix_row_wide(
                m_cur,
                cur.unsafe_bitcast[Float16](),
                cur.unsafe_offset(stack).unsafe_bitcast[Float16](),
                hc,
                hidden,
                inv_hc,
            )
            var h_s = DMAOps.submit_linear(
                UInt32(tid),
                m_cur.unsafe_bitcast[UInt8](),
                UInt32(hidden * 2),
                mixed.unsafe_offset(t * hidden).unsafe_bitcast[UInt8](),
                True,
                0,
            )
            if par == 0:
                h_st0 = h_s
                st0 = True
            else:
                h_st1 = h_s
                st1 = True
            h_n = h_n2
            par = 1 - par
            t = t_next
        if st0:
            _ = DMAOps.wait(h_st0)
        if st1:
            _ = DMAOps.wait(h_st1)
        return
    for t in range(first, rows, workers):
        _ = DMAOps.submit_linear(
            UInt32(tid),
            up.unsafe_offset(t * width).unsafe_bitcast[UInt8](),
            UInt32(width * 2),
            u_v.unsafe_bitcast[UInt8](),
            False,
            0,
        )
        var h_n = DMAOps.submit_linear(
            UInt32(tid),
            normed.unsafe_offset(t * width).unsafe_bitcast[UInt8](),
            UInt32(width * 2),
            n_v.unsafe_bitcast[UInt8](),
            True,
            1,
        )
        _ = DMAOps.wait(h_n)
        _hc_mix_row_wide(m_v, u_v, n_v, hc, hidden, inv_hc)
        _ = DMAOps.wait(
            DMAOps.submit_linear(
                UInt32(tid),
                m_v.unsafe_bitcast[UInt8](),
                UInt32(hidden * 2),
                mixed.unsafe_offset(t * hidden).unsafe_bitcast[UInt8](),
                True,
                0,
            )
        )


@inline(.never)
def _hc_write_rows[
    num_cores: Int
](
    out_hs: F16Ptr,
    hs: F16Ptr,
    y: F16Ptr,
    inject: F16Ptr,
    rows: Int,
    hidden: Int,
    hc: Int,
    eps_unused: Int,
):
    """Prefill write: per token, every stream gains the block output times its
    injection weight. Workers take blocks of `_TOKEN_BLOCK` tokens (the
    block's inject dots are one 64-byte load). HVX threads only."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var effective_num_cores = min(num_cores, Int(npu_num_cores()))
    var workers = effective_num_cores * NUM_COMPUTE_THREADS
    var width = hc * hidden
    var stack = _vtcm(width * 2)
    var ybytes = _vtcm(hidden * 2)
    # Two token buffers each of `hs`, `y` and `o`: the next token's loads and
    # the previous token's store are in flight while this token computes.
    var per_thread = 4 * stack + 2 * ybytes + _vtcm(_TOKEN_BLOCK * hc * 2)
    var vtcm = VTCMAllocator()
    var mine = vtcm.alloc(NUM_COMPUTE_THREADS * per_thread).unsafe_offset(
        tid * per_thread
    )
    var hs_v = mine.unsafe_bitcast[Float16]()
    var o_v = mine.unsafe_offset(2 * stack).unsafe_bitcast[Float16]()
    var y_v = mine.unsafe_offset(4 * stack).unsafe_bitcast[Float16]()
    var gains = mine.unsafe_offset(4 * stack + 2 * ybytes).unsafe_bitcast[
        Float16
    ]()
    var first = Int(npu_core_idx()) + effective_num_cores * tid
    var nblocks = ceildiv(rows, _TOKEN_BLOCK)
    var inv_hc = Float16(1.0) / Float16(hc)
    for b in range(first, nblocks, workers):
        var t0 = b * _TOKEN_BLOCK
        var nt = min(_TOKEN_BLOCK, rows - t0)
        _ = DMAOps.submit_linear(
            UInt32(tid),
            inject.unsafe_offset(t0 * hc).unsafe_bitcast[UInt8](),
            UInt32(_TOKEN_BLOCK * hc * 2),
            gains.unsafe_bitcast[UInt8](),
            False,
            0,
        )
        _ = DMAOps.submit_linear(
            UInt32(tid),
            hs.unsafe_offset(t0 * width).unsafe_bitcast[UInt8](),
            UInt32(width * 2),
            hs_v.unsafe_bitcast[UInt8](),
            False,
            0,
        )
        var h_y = DMAOps.submit_linear(
            UInt32(tid),
            y.unsafe_offset(t0 * hidden).unsafe_bitcast[UInt8](),
            UInt32(hidden * 2),
            y_v.unsafe_bitcast[UInt8](),
            True,
            1,
        )
        var st0 = False
        var st1 = False
        var h_st0: UInt32 = 0
        var h_st1: UInt32 = 0
        for i in range(nt):
            var par = i & 1
            _ = DMAOps.wait(h_y)
            if i == 0:
                _gains(gains, _TOKEN_BLOCK * hc, inv_hc)
            if i + 1 < nt:
                var np = par ^ 1
                _ = DMAOps.submit_linear(
                    UInt32(tid),
                    hs.unsafe_offset((t0 + i + 1) * width).unsafe_bitcast[
                        UInt8
                    ](),
                    UInt32(width * 2),
                    hs_v.unsafe_offset(np * width).unsafe_bitcast[UInt8](),
                    False,
                    0,
                )
                h_y = DMAOps.submit_linear(
                    UInt32(tid),
                    y.unsafe_offset((t0 + i + 1) * hidden).unsafe_bitcast[
                        UInt8
                    ](),
                    UInt32(hidden * 2),
                    y_v.unsafe_offset(np * hidden).unsafe_bitcast[UInt8](),
                    True,
                    1,
                )
            # The store that last read this `o` buffer (token i - 2) is done
            # before the buffer is rewritten.
            if par == 0 and st0:
                _ = DMAOps.wait(h_st0)
                st0 = False
            if par == 1 and st1:
                _ = DMAOps.wait(h_st1)
                st1 = False
            var o_cur = o_v.unsafe_offset(par * width)
            _hc_write_cols(
                o_cur,
                hs_v.unsafe_offset(par * width),
                y_v.unsafe_offset(par * hidden),
                gains.unsafe_offset(i * hc),
                1,
                hc,
                hidden,
            )
            var h_o = DMAOps.submit_linear(
                UInt32(tid),
                o_cur.unsafe_bitcast[UInt8](),
                UInt32(width * 2),
                out_hs.unsafe_offset((t0 + i) * width).unsafe_bitcast[UInt8](),
                True,
                0,
            )
            if par == 0:
                h_st0 = h_o
                st0 = True
            else:
                h_st1 = h_o
                st1 = True
        if st0:
            _ = DMAOps.wait(h_st0)
        if st1:
            _ = DMAOps.wait(h_st1)


# --------------------------------------------------------------------------
# Drivers. Their global barriers are at this level; every phase is its own
# `@inline(.never)` function.


@always_inline
def hc_read_decode_body[
    num_cores: Int,
    max_rows: Int,
    eps: Float32,
    mxfp6: Bool = False,
    stamp_base: Int = -1,
    fused: Bool = DRAGONFLY_HC_READ_FUSED,
    down_resident: Bool = False,
    wait_stamp: Int = -1,
    down_slot: Int = HCB_DOWN_SLOT,
    mxfp8: Bool = False,
    stream_site: Int = HCS_SLOT,
    stream_dbg: Int = 0,
    stream_prefetched: Bool = False,
    stream_stop: Int = 99,
    stream_load_mask: Int = 0xFF,
](
    x: F16Ptr,
    inject: F16Ptr,
    hs: F16Ptr,
    norm_w: F16Ptr,
    w_down: U8Ptr,
    w_up: U8Ptr,
    w_inject: F16Ptr,
    arena: U8Ptr,
    s: HcSiteScratch,
    rows: Int,
    hidden: Int,
    hc: Int,
    lowrank: Int,
    down_handle: UInt32 = 0,
    down_pending: Bool = False,
    down_valid: Bool = True,
):
    """`hs [rows, hc * hidden]` to `x [rows, hidden]` and `inject [rows, hc]`
    (the raw dots; `hc_write_body` turns them into gains), `rows <=
    max_rows`."""
    comptime if mxfp8:
        # The column-sliced streaming read (`rows` is the same on every core).
        debug_assert(
            rows <= HCS_MAX_ROWS, "the stream read takes up to 24 rows"
        )
        hc_read_decode_stream_body[
            num_cores,
            eps,
            stream_site,
            stamp_base,
            stream_dbg,
            stream_prefetched,
            stream_stop,
            stream_load_mask,
        ](
            x,
            inject,
            hs,
            norm_w,
            w_down,
            w_up,
            w_inject,
            rows,
            hidden,
            hc,
            lowrank,
        )
        return
    var width = hc * hidden
    var low = region[Float16](arena, s.lowrank)
    comptime assert not down_resident or (
        fused and not mxfp6 and not mxfp8
    ), "a resident W_down needs the fused fp16 read"
    comptime assert not (mxfp6 and mxfp8), "one grid format"
    comptime if fused and not mxfp6 and not mxfp8:
        comptime assert (
            max_rows <= RESIDENT_MAX_ROWS
        ), "NORMED_SLOT holds RESIDENT_MAX_ROWS rows"
        _hc_norm_local_phase[num_cores](
            inject, hs, norm_w, w_inject, rows, hidden, hc, eps
        )
        comptime if stamp_base >= 0:
            glm53_stamp(stamp_base)
        comptime if down_resident:
            if down_pending:
                hc_down_prefetch_wait[num_cores](down_handle, lowrank, width)
            core_barrier()
            comptime if wait_stamp >= 0:
                glm53_stamp(wait_stamp)
            if down_valid and hc_down_resident_fits[num_cores, down_slot](
                lowrank, width
            ):
                _gemv_rows_resident[num_cores, max_rows](
                    low,
                    _normed_slot(),
                    _down_slot[down_slot](),
                    rows,
                    width,
                    lowrank,
                )
            else:
                _gemv_rows_prestaged[num_cores, max_rows](
                    low,
                    _normed_slot(),
                    w_down.unsafe_bitcast[Float16](),
                    rows,
                    width,
                    lowrank,
                )
        else:
            _gemv_rows_prestaged[num_cores, max_rows](
                low,
                _normed_slot(),
                w_down.unsafe_bitcast[Float16](),
                rows,
                width,
                lowrank,
            )
        global_barrier[num_cores]()
        comptime if stamp_base >= 0:
            glm53_stamp(stamp_base + 1)
        _hc_up_mix_phase[num_cores](
            x, low, w_up.unsafe_bitcast[Float16](), rows, hidden, hc, lowrank
        )
        global_barrier[num_cores]()
        return
    var normed = region[Float16](arena, s.normed)
    var up = region[Float16](arena, s.up)
    _hc_norm_phase[num_cores](normed, hs, norm_w, rows, hidden, hc, eps)
    global_barrier[num_cores]()
    comptime if stamp_base >= 0:
        glm53_stamp(stamp_base)
    _hc_gemv_phase[num_cores, max_rows, mxfp6](
        low, inject, normed, w_down, w_inject, rows, width, lowrank, hc
    )
    global_barrier[num_cores]()
    comptime if stamp_base >= 0:
        glm53_stamp(stamp_base + 1)
    _hc_lowrank_phase(low, low, rows, lowrank, hc)
    global_barrier[num_cores]()
    comptime if stamp_base >= 0:
        glm53_stamp(stamp_base + 2)
    _hc_up_phase[num_cores, max_rows, mxfp6](
        up, low, w_up, rows, lowrank, width
    )
    global_barrier[num_cores]()
    comptime if stamp_base >= 0:
        glm53_stamp(stamp_base + 3)
    _hc_mix_phase[num_cores](x, up, normed, rows, hidden, hc)
    global_barrier[num_cores]()


@always_inline
def hc_read_prefill_body[
    num_cores: Int, eps: Float32, mxfp6: Bool = False, mxfp8: Bool = False
](
    x: F16Ptr,
    inject: F16Ptr,
    hs: F16Ptr,
    norm_w: F16Ptr,
    w_down: U8Ptr,
    w_up: U8Ptr,
    w_inject: F16Ptr,
    arena: U8Ptr,
    s: HcSiteScratch,
    b_scratch: U8Ptr,
    rows: Int,
    hidden: Int,
    hc: Int,
    lowrank: Int,
    pipe: Bool = False,
):
    """The same read for any `rows`: per-token norm and inject dots, the two
    low-rank products as HMX GEMMs (`b_scratch` sized by
    `hc_prefill_b_scratch_bytes`; `w_down` / `w_up` fp16 bytes."""
    var width = hc * hidden
    var normed = region[Float16](arena, s.normed)
    var low = region[Float16](arena, s.lowrank)
    var up = region[Float16](arena, s.up)
    _hc_norm_inject_rows[num_cores](
        normed, inject, hs, norm_w, w_inject, rows, hidden, hc, eps, pipe
    )
    global_barrier[num_cores]()
    comptime if mxfp8:
        gemm_mxfp8_stage[num_cores, True](
            low, normed, w_down, rows, width, lowrank
        )
    elif mxfp6:
        gemm_mxfp6_stage[num_cores](low, normed, w_down, rows, width, lowrank)
    else:
        gemm_fp16_stage[num_cores](
            low,
            normed,
            w_down.unsafe_bitcast[Float16](),
            b_scratch,
            rows,
            width,
            lowrank,
        )
    global_barrier[num_cores]()
    _hc_silu_stage[num_cores](
        low, rows * lowrank, Float16(1.0) / Float16(hc), pipe
    )
    global_barrier[num_cores]()
    comptime if mxfp8:
        gemm_mxfp8_stage[num_cores, True](up, low, w_up, rows, lowrank, width)
    elif mxfp6:
        gemm_mxfp6_stage[num_cores](up, low, w_up, rows, lowrank, width)
    else:
        gemm_fp16_stage[num_cores](
            up,
            low,
            w_up.unsafe_bitcast[Float16](),
            b_scratch,
            rows,
            lowrank,
            width,
        )
    global_barrier[num_cores]()
    _hc_mix_rows[num_cores](x, up, normed, rows, hidden, hc, pipe)
    global_barrier[num_cores]()


@always_inline
def hc_write_body[
    num_cores: Int
](
    out_hs: F16Ptr,
    hs: F16Ptr,
    y: F16Ptr,
    inject: F16Ptr,
    rows: Int,
    hidden: Int,
    hc: Int,
):
    """`out_hs[t, c] = hs[t, c] + 2 * sigmoid(inject[t, c] / hc) * y[t]`.
    Stream rows over the workers up to `HC_WRITE_MAX_ROWS` rows, tokens above.
    No barrier at the end; `out_hs` aliases nothing else."""
    if rows <= HC_WRITE_MAX_ROWS:
        _hc_write_rows_phase[num_cores](out_hs, hs, y, inject, rows, hidden, hc)
    else:
        _hc_write_rows[num_cores](out_hs, hs, y, inject, rows, hidden, hc, 0)


# --------------------------------------------------------------------------
# Column-sliced decode read of the MXFP8 arm. Every core
# owns 1/16 of three things.

comptime HCS_PASS_ROWS: Int = 4
"""Rows one pass of the streaming body's scratch holds (137,216 of the 160 KiB
`NORMED_SLOT`; 5 rows no longer fit). Wider batches run several passes."""
comptime HCS_MAX_ROWS: Int = 24
"""Most rows one streaming read takes (6 passes): the weights land once and
every pass reuses them, so a launch's rows read them once between them."""
comptime hc_once_for[lwf: Int]: Bool = (lwf & WF_DENSE_MX8) != 0
"""Whether a layer kernel built for the `w_fmt` slice `lwf` reads and writes its
HC sites once over all of a launch's rows (MXFP8 weights), not per row group."""
comptime HCS_DBG_NO_MC: Int = 1
"""`dbg` bit: skip the multicast exchanges (the gathered data stays zero),
to separate a weight-stream fault from an exchange fault. Results are wrong."""
comptime HCS_DBG_NO_W: Int = 2
"""`dbg` bit: skip the weight copies (the landing area is filled with a
valid MXFP8 byte); flags are published at once. Results are wrong."""
comptime HCS_DBG_NO_GEMV: Int = 4
"""`dbg` bit: skip both MXFP8 GEMV loops, to separate a GEMV fault from the
loads, norm, flags and stores. Results are wrong."""

comptime _HCS_LT: Int = ceildiv(_LOWRANK, _TILE_ROWS)
"""Row tiles of `W_down` (320 rows: 10)."""
comptime _HCS_DCH: Int = HCS_K_SLICE // _CHUNK_K
"""Chunks of a core's K slice (5)."""
comptime _HCS_UT: Int = HCS_COLS // _TILE_ROWS
"""Row tiles of a core's UP rows per stream (5)."""
comptime _HCS_UCH: Int = ceildiv(_LOWRANK, _CHUNK_K)
"""Chunks of the UP GEMV's K (3, the last one ragged)."""
comptime _HCS_LOWA: Int = _HCS_UCH * _CHUNK_K
"""Row stride of the activated low-rank operand, zero past `lowrank`."""
comptime _HCS_NCOPY: Int = _HCS_LT + _HC
"""Weight copies of a site: one per `W_down` tile then one per UP stream."""
comptime _HCS_PIECE: Int = (65408 // MX8_CHUNK_BYTES) * MX8_CHUNK_BYTES
"""Most bytes of one copy descriptor, whole chunks."""
comptime _HCS_DPIECES: Int = ceildiv(_HCS_DCH * MX8_CHUNK_BYTES, _HCS_PIECE)
comptime _HCS_UPIECES: Int = ceildiv(
    _HCS_UT * _HCS_UCH * MX8_CHUNK_BYTES, _HCS_PIECE
)
"""Descriptors a `W_down` tile / UP stream copy splits into (1 at 16 cores)."""

# Scratch offsets in `NORMED_SLOT` (free in the MXFP8 arm).
comptime _HCS_PARTF_MAX: Int = align_up(HCS_PASS_ROWS * (_LOWRANK + _HC), 32)
comptime _HCS_O_SS: Int = 0
comptime _HCS_O_LOW: Int = _HCS_O_SS + DRAGONFLY_NUM_CORES * HVX_VECTOR_SIZE
comptime _HCS_O_RED: Int = _HCS_O_LOW + DRAGONFLY_NUM_CORES * _HCS_PARTF_MAX * 4
comptime _HCS_O_HSK: Int = _HCS_O_RED + _HCS_PARTF_MAX * 4
comptime _HCS_O_NK: Int = _HCS_O_HSK + HCS_PASS_ROWS * HCS_K_SLICE * 2
comptime _HCS_O_WNK: Int = _HCS_O_NK + HCS_PASS_ROWS * HCS_K_SLICE * 2
comptime _HCS_O_WIK: Int = _HCS_O_WNK + HCS_K_SLICE * 2
comptime _HCS_O_HSB: Int = _HCS_O_WIK + _HC * HCS_K_SLICE * 2
comptime _HCS_O_WNB: Int = _HCS_O_HSB + HCS_PASS_ROWS * _HC * HCS_COLS * 2
comptime _HCS_O_NB: Int = _HCS_O_WNB + _HC * HCS_COLS * 2
comptime _HCS_O_UP: Int = _HCS_O_NB + HCS_PASS_ROWS * _HC * HCS_COLS * 2
comptime _HCS_O_MIX: Int = _HCS_O_UP + HCS_PASS_ROWS * _HC * HCS_COLS * 2
comptime _HCS_O_LOWA: Int = _HCS_O_MIX + align_up(
    HCS_PASS_ROWS * HCS_COLS * 2, HVX_VECTOR_SIZE
)
comptime _HCS_O_INV: Int = _HCS_O_LOWA + HCS_PASS_ROWS * _HCS_LOWA * 2
comptime _HCS_O_ACC: Int = _HCS_O_INV + HVX_VECTOR_SIZE
comptime _HCS_O_END: Int = _HCS_O_ACC + 8 * HCS_PASS_ROWS * _ACC_BYTES

# Flag lines in `LOW_SLOT`, after the exchange bookkeeping.
comptime _HCS_F_LOAD: Int = 0
comptime _HCS_F_SS: Int = 1
comptime _HCS_F_G1: Int = 2
comptime _HCS_F_PART: Int = 3
comptime _HCS_F_G2: Int = 4
comptime _HCS_F_W: Int = 5
comptime _HCS_F_LINES: Int = _HCS_F_W + _HCS_NCOPY
comptime _HCS_FLAGS_AT: Int = align_up(MC_STATE_BYTES, HVX_VECTOR_SIZE)


@always_inline
def _hcs_vt[slot: Int]() -> Int:
    """This core's VTCM address of the resident slot at `slot`."""
    return Int(resident_slot[UInt8, slot]())


@always_inline
def _hcs_ptr[slot: Int]() -> U8Ptr:
    """This core's resident slot at `slot` as a mutable byte pointer."""
    return resident_slot[UInt8, slot]().unsafe_origin_cast[MutUnsafeAnyOrigin]()


comptime _HCS_NHANDLES: Int = _HCS_LT * _HCS_DPIECES + _HC * _HCS_UPIECES
"""DMA handles of one site's weight copies: `W_down` tiles, then UP streams."""


@always_inline
def _hcs_handles() -> U32Ptr:
    """The DMA thread's handle store, in VTCM past the scratch (`_HCS_O_END`):
    4 cores make the handles 144 B, too large to build or copy on that thread.
    The last words of `NORMED_SLOT` hold `moe_layer._shared_handles`, which
    asserts that the two ranges are disjoint.
    """
    comptime assert (
        align_up(_HCS_O_END, HVX_VECTOR_SIZE) + 4 * _HCS_NHANDLES
        <= NORMED_SLOT_BYTES
    ), "the HC stream handles leave NORMED_SLOT"
    return U32Ptr(
        unsafe_from_address=_hcs_vt[NORMED_SLOT]()
        + align_up(_HCS_O_END, HVX_VECTOR_SIZE)
    )


@always_inline
def _hcs_part_bytes(rows: Int, lowrank: Int, hc: Int) -> Int:
    """Bytes of one core's gathered partial: `rows * lowrank` DOWN sums then
    `rows * hc` inject dots, fp32, padded to whole vectors."""
    return align_up(rows * (lowrank + hc) * 4, HVX_VECTOR_SIZE)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _hcs_sumsq(x: F16Ptr, n: Int) -> Float32:
    """Sum of squares of `n` fp16 (a multiple of 64), fp32 accumulation."""
    var acc = SIMD[DType.float32, _VEC_W](0)
    for k in range(0, n, _VEC_W):
        var v = x.unsafe_load[width=_VEC_W](k)
        acc = fmac_sf_hf[DType.float16, _VEC_W](acc, v, v)
    return reduce_add(acc)[0]


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _hcs_dot(a: F16Ptr, b: F16Ptr, n: Int) -> Float32:
    """Dot of two `n`-long fp16 rows (`n` a multiple of 64), fp32."""
    var acc = SIMD[DType.float32, _VEC_W](0)
    for k in range(0, n, _VEC_W):
        acc = fmac_sf_hf[DType.float16, _VEC_W](
            acc, a.unsafe_load[width=_VEC_W](k), b.unsafe_load[width=_VEC_W](k)
        )
    return reduce_add(acc)[0]


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _hcs_norm_apply[
    W: Int
](dst: F16Ptr, x: F16Ptr, w: F16Ptr, n: Int, inv_scalar: Float32):
    """`_hc_norm_row`'s second pass over `n` elements (a multiple of `W`)
    with the inverse rms given: `fp16(x * inv) * fp16(1 + w)` in fp16."""
    var inv = SIMD[DType.float32, W](inv_scalar)
    var one = SIMD[DType.float32, W](1.0)
    for k in range(0, n, W):
        var nv = (x.unsafe_load[width=W](k).cast[DType.float32]() * inv).cast[
            DType.float16
        ]()
        var sv = (w.unsafe_load[width=W](k).cast[DType.float32]() + one).cast[
            DType.float16
        ]()
        dst.unsafe_store[width=W](k, nv * sv)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _hcs_cast_silu(dst: F16Ptr, red: F32Ptr, n: Int, scale: Float16):
    """`dst = silu(fp16(red) * scale)` over `n` floats (a multiple of 64)."""
    for k in range(0, n, _VEC_W):
        dst.unsafe_store[width=_VEC_W](
            k, red.unsafe_load[width=_VEC_W](k).cast[DType.float16]()
        )
    _hc_silu_rows(dst, n, scale)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _hcs_gemv_tile[
    M: Int, to_f16: Bool
](
    dst: U8Ptr,
    out_stride: Int,
    acc: F32Ptr,
    chunks: U8Ptr,
    a: I32Ptr,
    a_row_pairs: Int,
    nch: Int,
):
    """One 32-row output tile of `M` activation rows over `nch` chunks at
    `chunks` (MXFP8, 4,224 B each, 128-byte aligned): the single-row fold
    with the block scale applied once and aligned loads."""
    comptime if M == 1:
        acc.unsafe_store[width=_LANES](0, SIMD[DType.float32, _LANES](0))
        _gemv_accumulate_mxfp8[True, True](acc, chunks, a, nch)
    else:
        comptime for m in range(M):
            acc.unsafe_store[width=_LANES](
                m * _LANES, SIMD[DType.float32, _LANES](0)
            )
        _gemv_accumulate_mxfp8_batched[M](acc, chunks, a, a_row_pairs, nch)
    comptime for m in range(M):
        var halves = acc.unsafe_load[width=_LANES](m * _LANES).split()
        var v = rebind[SIMD[DType.float32, _HALF_LANES]](halves[0]) + rebind[
            SIMD[DType.float32, _HALF_LANES]
        ](halves[1])
        comptime if to_f16:
            dst.unsafe_offset(m * out_stride * 2).unsafe_bitcast[
                Float16
            ]().unsafe_store[width=_HALF_LANES](0, v.cast[DType.float16]())
        else:
            dst.unsafe_offset(m * out_stride * 4).unsafe_bitcast[
                Float32
            ]().unsafe_store[width=_HALF_LANES, alignment=HVX_VECTOR_SIZE](0, v)


def _hcs_last_load[load_mask: Int, bit: Int]() -> Bool:
    """Returns whether load `bit` is the last one `load_mask` issues."""
    return ((load_mask & 31) >> (bit + 1)) == 0


@inline(.never)
def _hcs_dma_role[
    site: Int,
    stamp_base: Int,
    dbg: Int,
    prefetched: Bool,
    stop: Int = 99,
    load_mask: Int = 0xFF,
](
    hs: F16Ptr,
    norm_w: F16Ptr,
    w_down: U8Ptr,
    w_up: U8Ptr,
    w_inject: F16Ptr,
    rows: Int,
    hidden: Int,
    hc: Int,
    lowrank: Int,
):
    """The streaming read's DMA thread: the activation and norm loads, the
    sumsq all-gather, the weight stream, the partial all-gather (flat gathers, a fence between). Never
    executes HVX; every handle it issues it waits."""
    var t = UInt32(dma_thread_id())
    var core = Int(npu_core_idx())
    var K = hc * hidden
    # Loads an earlier stage left in flight on this thread (the GDN core's
    # launch-start prefetch) finish here, not inside a multicast's drain.
    _ = hexagon_dm_wait()
    var scratch = _hcs_vt[NORMED_SLOT]()
    var flags = _hcs_vt[LOW_SLOT]() + _HCS_FLAGS_AT
    var ctx = McCtx.make(_hcs_ptr[LOW_SLOT]())
    var kslice = core * HCS_K_SLICE
    comptime if stop <= 0:
        # Stage 0: pointer setup only.
        return
    # One queue: only the last load takes a handle (ordered), covering the rest.
    var h_ld: UInt32 = 0
    comptime if (load_mask & 1) != 0:
        h_ld = DMAOps.submit_2d_unsafe(
            t,
            hs.unsafe_offset(kslice).unsafe_bitcast[UInt8](),
            U8Ptr(unsafe_from_address=scratch + _HCS_O_HSK),
            UInt32(rows),
            UInt32(HCS_K_SLICE * 2),
            UInt32(HCS_K_SLICE * 2),
            UInt32(K * 2),
            _hcs_last_load[load_mask, 0](),
            UInt32(1) if _hcs_last_load[load_mask, 0]() else UInt32(0),
        )
    comptime if (load_mask & 2) != 0:
        h_ld = DMAOps.submit_linear_burst(
            t,
            norm_w.unsafe_offset(kslice).unsafe_bitcast[UInt8](),
            HCS_K_SLICE * 2,
            U8Ptr(unsafe_from_address=scratch + _HCS_O_WNK),
            _hcs_last_load[load_mask, 1](),
        )
    comptime if (load_mask & 4) != 0:
        h_ld = DMAOps.submit_2d_unsafe(
            t,
            w_inject.unsafe_offset(kslice).unsafe_bitcast[UInt8](),
            U8Ptr(unsafe_from_address=scratch + _HCS_O_WIK),
            UInt32(hc),
            UInt32(HCS_K_SLICE * 2),
            UInt32(HCS_K_SLICE * 2),
            UInt32(K * 2),
            _hcs_last_load[load_mask, 2](),
            UInt32(1) if _hcs_last_load[load_mask, 2]() else UInt32(0),
        )
    comptime if (load_mask & 8) != 0:
        h_ld = DMAOps.submit_2d_unsafe(
            t,
            hs.unsafe_offset(core * HCS_COLS).unsafe_bitcast[UInt8](),
            U8Ptr(unsafe_from_address=scratch + _HCS_O_HSB),
            UInt32(rows * hc),
            UInt32(HCS_COLS * 2),
            UInt32(HCS_COLS * 2),
            UInt32(hidden * 2),
            _hcs_last_load[load_mask, 3](),
            UInt32(1) if _hcs_last_load[load_mask, 3]() else UInt32(0),
        )
    comptime if (load_mask & 16) != 0:
        h_ld = DMAOps.submit_2d_unsafe(
            t,
            norm_w.unsafe_offset(core * HCS_COLS).unsafe_bitcast[UInt8](),
            U8Ptr(unsafe_from_address=scratch + _HCS_O_WNB),
            UInt32(hc),
            UInt32(HCS_COLS * 2),
            UInt32(HCS_COLS * 2),
            UInt32(hidden * 2),
            _hcs_last_load[load_mask, 4](),
            UInt32(1) if _hcs_last_load[load_mask, 4]() else UInt32(0),
        )
    comptime if (load_mask & 31) != 0:
        _ = DMAOps.wait(h_ld)
    ls_publish(ls_line(flags, _HCS_F_LOAD))
    comptime if stop <= 1:
        # Stage 1: loads waited and published.
        return

    ls_wait(ls_line(flags, _HCS_F_SS), 1)
    comptime if (dbg & HCS_DBG_NO_MC) == 0:
        _ = mc_flat_gather(
            ctx,
            U8Ptr(unsafe_from_address=scratch + _HCS_O_SS),
            HVX_VECTOR_SIZE,
            HVX_VECTOR_SIZE,
            ctx.full(),
        )
    ls_publish(ls_line(flags, _HCS_F_G1))
    # Both gathers use syncpoint `core`; the fence (overlapped with the HVX
    # norm work above) makes every core's first wait done before the second
    # gather re-arms it.
    comptime if (dbg & HCS_DBG_NO_MC) == 0:
        _ = mc_fence(ctx)
    comptime if stamp_base >= 0:
        glm53_stamp(stamp_base)
    comptime if stop <= 2:
        # Stage 2: sumsq gather handshake done.
        return

    # The weights go out after the sumsq multicast so the multicast is not
    # queued behind them.
    var site_base = _hcs_vt[site]()
    # No aggregate of 64 bytes or more is built or copied on this thread: the
    # handles live in VTCM and the addresses are computed per copy, so no
    # vector memcpy or fill can be emitted on the DMA thread.
    var hh = _hcs_handles()
    comptime if prefetched or (dbg & HCS_DBG_NO_W) != 0:
        # The weights are in the landing area already (`hcs_prefetch_begin`,
        # waited by this thread before the read) or skipped by `dbg`.
        comptime for i in range(_HCS_NCOPY):
            ls_publish(ls_line(flags, _HCS_F_W + i))
    else:
        var down_tile = (K // _CHUNK_K) * MX8_CHUNK_BYTES
        var own_down = (kslice // _CHUNK_K) * MX8_CHUNK_BYTES
        var up_tile = _HCS_UCH * MX8_CHUNK_BYTES
        comptime for i in range(_HCS_LT):
            comptime for q in range(_HCS_DPIECES):
                hh.unsafe_store(
                    i * _HCS_DPIECES + q,
                    DMAOps.submit_linear_copy(
                        t,
                        U8Ptr(
                            unsafe_from_address=Int(w_down)
                            + i * down_tile
                            + own_down
                            + q * _HCS_PIECE
                        ),
                        min(
                            _HCS_PIECE,
                            _HCS_DCH * MX8_CHUNK_BYTES - q * _HCS_PIECE,
                        ),
                        U8Ptr(
                            unsafe_from_address=site_base
                            + i * _HCS_DCH * MX8_CHUNK_BYTES
                            + q * _HCS_PIECE
                        ),
                        0,
                    ),
                )
        comptime for s in range(_HC):
            var tile0 = s * (hidden // _TILE_ROWS) + core * _HCS_UT
            comptime for q in range(_HCS_UPIECES):
                hh.unsafe_store(
                    _HCS_LT * _HCS_DPIECES + s * _HCS_UPIECES + q,
                    DMAOps.submit_linear_copy(
                        t,
                        U8Ptr(
                            unsafe_from_address=Int(w_up)
                            + tile0 * up_tile
                            + q * _HCS_PIECE
                        ),
                        min(_HCS_PIECE, _HCS_UT * up_tile - q * _HCS_PIECE),
                        U8Ptr(
                            unsafe_from_address=site_base
                            + HCS_DOWN_BYTES
                            + s * _HCS_UT * up_tile
                            + q * _HCS_PIECE
                        ),
                        0,
                    ),
                )
        comptime assert (
            HCS_DOWN_BYTES + _HC * _HCS_UT * _HCS_UCH * MX8_CHUNK_BYTES
            <= HCS_SITE_BYTES
        ), "an HC stream copy leaves the landing area"
        comptime for i in range(_HCS_LT):
            comptime for q in range(_HCS_DPIECES):
                _ = DMAOps.wait(hh.unsafe_load(i * _HCS_DPIECES + q))
            ls_publish(ls_line(flags, _HCS_F_W + i))
        comptime for s in range(_HC):
            comptime for q in range(_HCS_UPIECES):
                _ = DMAOps.wait(
                    hh.unsafe_load(
                        _HCS_LT * _HCS_DPIECES + s * _HCS_UPIECES + q
                    )
                )
            ls_publish(ls_line(flags, _HCS_F_W + _HCS_LT + s))

    comptime if stamp_base >= 0:
        glm53_stamp(stamp_base + 1)
    comptime if stop <= 3:
        # Stage 3: weight flags published (no weight DMA left in flight).
        return

    ls_wait(ls_line(flags, _HCS_F_PART), 1)
    var pb = _hcs_part_bytes(rows, lowrank, hc)
    debug_assert(
        _HCS_O_LOW + DRAGONFLY_NUM_CORES * pb <= _HCS_O_RED,
        "the gathered partials overflow their region",
    )
    comptime if (dbg & HCS_DBG_NO_MC) == 0:
        _ = mc_flat_gather(
            ctx,
            U8Ptr(unsafe_from_address=scratch + _HCS_O_LOW),
            pb,
            pb,
            ctx.full(),
        )
    ls_publish(ls_line(flags, _HCS_F_G2))
    comptime if stamp_base >= 0:
        glm53_stamp(stamp_base + 2)


@inline(.never)
def _hcs_hvx_role[
    num_cores: Int,
    eps: Float32,
    site: Int,
    stamp_base: Int,
    dbg: Int,
    stop: Int = 99,
    load_mask: Int = 0xFF,
](x: F16Ptr, inject: F16Ptr, rows: Int, hidden: Int, hc: Int, lowrank: Int,):
    """The streaming read's HVX threads: sumsq, norm, inject dots, the split-K
    DOWN GEMV, the reduced silu, the UP rows, the mix and the stores. They
    wait only on flags their own core's DMA thread sets."""
    var tid = Int(npu_thread_idx())
    var nh = num_hvx_threads()
    var core = Int(npu_core_idx())
    var cores = min(num_cores, Int(npu_num_cores()))
    var scratch = _hcs_vt[NORMED_SLOT]()
    var flags = _hcs_vt[LOW_SLOT]() + _HCS_FLAGS_AT
    var pb = _hcs_part_bytes(rows, lowrank, hc)
    var part = F32Ptr(unsafe_from_address=scratch + _HCS_O_LOW + core * pb)
    var ss = F32Ptr(unsafe_from_address=scratch + _HCS_O_SS)
    var inv = F32Ptr(unsafe_from_address=scratch + _HCS_O_INV)
    var hsk = F16Ptr(unsafe_from_address=scratch + _HCS_O_HSK)
    var nk = F16Ptr(unsafe_from_address=scratch + _HCS_O_NK)
    var wnk = F16Ptr(unsafe_from_address=scratch + _HCS_O_WNK)
    var wik = F16Ptr(unsafe_from_address=scratch + _HCS_O_WIK)
    var hsb = F16Ptr(unsafe_from_address=scratch + _HCS_O_HSB)
    var wnb = F16Ptr(unsafe_from_address=scratch + _HCS_O_WNB)
    var nb = F16Ptr(unsafe_from_address=scratch + _HCS_O_NB)
    var upp = F16Ptr(unsafe_from_address=scratch + _HCS_O_UP)
    var mix = F16Ptr(unsafe_from_address=scratch + _HCS_O_MIX)
    var lowa = F16Ptr(unsafe_from_address=scratch + _HCS_O_LOWA)
    var red = F32Ptr(unsafe_from_address=scratch + _HCS_O_RED)
    var acc = F32Ptr(
        unsafe_from_address=scratch
        + _HCS_O_ACC
        + tid * HCS_PASS_ROWS * _ACC_BYTES
    )
    var inv_hc = Float16(1.0) / Float16(hc)
    comptime if stop <= 0:
        # Stage 0: pointer setup only.
        return

    comptime if (load_mask & 0x20) != 0:
        if tid == 0:
            # Zeroed lanes the gathers and the UP GEMV read but nothing writes.
            for i in range(pb // 4):
                part.unsafe_offset(i)[] = 0
            for i in range(HVX_VECTOR_SIZE // 4):
                ss.unsafe_offset(core * (HVX_VECTOR_SIZE // 4) + i)[] = 0
            var la = lowa
            for i in range(rows * _HCS_LOWA):
                la.unsafe_offset(i)[] = 0
    comptime if (dbg & HCS_DBG_NO_W) != 0 and (load_mask & 0x40) != 0:
        # No weight stream: give the GEMVs valid MXFP8 bytes. Byte 100 is an in-
        # range block scale (95..134, `_gemv_chunk_mxfp8`'s debug_assert fires
        # on VTCM garbage) and a finite E4M3 code.
        if tid == 0:
            var wp = U8Ptr(unsafe_from_address=_hcs_vt[site]())
            for i in range(HCS_SITE_BYTES):
                wp.unsafe_offset(i)[] = 100
    comptime if (dbg & HCS_DBG_NO_MC) != 0 and (load_mask & 0x80) != 0:
        if tid == 0:
            for i in range(DRAGONFLY_NUM_CORES * (HVX_VECTOR_SIZE // 4)):
                ss.unsafe_offset(i)[] = 0
            for i in range(DRAGONFLY_NUM_CORES * pb // 4):
                F32Ptr(unsafe_from_address=scratch + _HCS_O_LOW).unsafe_offset(
                    i
                )[] = 0
    sync_hvx_threads(UInt32(tid))
    ls_wait(ls_line(flags, _HCS_F_LOAD), 1)
    comptime if stop <= 1:
        # Stage 1: loads landed.
        return

    # Sum of squares of this core's K slice (one stream's columns).
    for r in range(tid, rows, nh):
        ss.unsafe_offset(core * (HVX_VECTOR_SIZE // 4) + r)[] = _hcs_sumsq(
            hsk.unsafe_offset(r * HCS_K_SLICE), HCS_K_SLICE
        )
    sync_hvx_threads(UInt32(tid))
    if tid == 0:
        ls_publish(ls_line(flags, _HCS_F_SS))
    ls_wait(ls_line(flags, _HCS_F_G1), 1)
    comptime if stop <= 2:
        # Stage 2: sumsq and its gather handshake.
        return

    # Per-(row, stream) inverse rms: the cores of a stream hold its partials.
    if tid == 0:
        for r in range(rows):
            for s in range(hc):
                var tot = Float32(0)
                for c in range(cores):
                    if (c * HCS_K_SLICE) // hidden == s:
                        tot += ss.unsafe_offset(
                            c * (HVX_VECTOR_SIZE // 4) + r
                        )[]
                var mean = tot / Float32(hidden)
                inv.unsafe_offset(r * hc + s)[] = Float32(1.0) / sqrt(
                    mean + eps
                )
    sync_hvx_threads(UInt32(tid))
    var my_stream = (core * HCS_K_SLICE) // hidden
    for r in range(tid, rows, nh):
        _hcs_norm_apply[_VEC_W](
            nk.unsafe_offset(r * HCS_K_SLICE),
            hsk.unsafe_offset(r * HCS_K_SLICE),
            wnk,
            HCS_K_SLICE,
            inv.unsafe_offset(r * hc + my_stream)[],
        )
    for item in range(tid, rows * hc, nh):
        var s = item % hc
        _hcs_norm_apply[_COL_GROUP](
            nb.unsafe_offset(item * HCS_COLS),
            hsb.unsafe_offset(item * HCS_COLS),
            wnb.unsafe_offset(s * HCS_COLS),
            HCS_COLS,
            inv.unsafe_offset(item)[],
        )
    sync_hvx_threads(UInt32(tid))
    # The inject dots of this K slice, summed over cores with the DOWN sums.
    for item in range(tid, rows * hc, nh):
        var r = item // hc
        var j = item % hc
        part.unsafe_offset(rows * lowrank + item)[] = _hcs_dot(
            nk.unsafe_offset(r * HCS_K_SLICE),
            wik.unsafe_offset(j * HCS_K_SLICE),
            HCS_K_SLICE,
        )
    sync_hvx_threads(UInt32(tid))
    comptime if stamp_base >= 0:
        glm53_stamp(stamp_base)
    comptime if stop <= 3:
        # Stage 3: inverse rms, norm, inject dots.
        return

    # Split-K DOWN over this core's chunks, row tile `i` waiting for its copy.
    var site_base = _hcs_vt[site]()
    for i in range(tid, _HCS_LT, nh):
        ls_wait(ls_line(flags, _HCS_F_W + i), 1)
        comptime for m in range(1, HCS_PASS_ROWS + 1):
            if rows == m and (dbg & HCS_DBG_NO_GEMV) == 0:
                _hcs_gemv_tile[m, False](
                    U8Ptr(unsafe_from_address=Int(part) + i * _TILE_ROWS * 4),
                    lowrank,
                    acc,
                    U8Ptr(
                        unsafe_from_address=site_base
                        + i * _HCS_DCH * MX8_CHUNK_BYTES
                    ),
                    I32Ptr(unsafe_from_address=Int(nk)),
                    HCS_K_SLICE // 2,
                    _HCS_DCH,
                )
    sync_hvx_threads(UInt32(tid))
    comptime if stamp_base >= 0:
        glm53_stamp(stamp_base + 1)
    if tid == 0:
        ls_publish(ls_line(flags, _HCS_F_PART))
    ls_wait(ls_line(flags, _HCS_F_G2), 1)
    comptime if stop <= 4:
        # Stage 4: DOWN GEMV loop and the partial handshake.
        return

    mc_reduce_f32(
        red,
        F32Ptr(unsafe_from_address=scratch + _HCS_O_LOW),
        pb // 4,
        cores,
        pb // 4,
        tid,
        nh,
    )
    sync_hvx_threads(UInt32(tid))
    if core == 0 and tid == 0:
        for item in range(rows * hc):
            inject.unsafe_offset(item)[] = red.unsafe_offset(
                rows * lowrank + item
            )[].cast[DType.float16]()
        _syncht()
    for r in range(tid, rows, nh):
        _hcs_cast_silu(
            lowa.unsafe_offset(r * _HCS_LOWA),
            red.unsafe_offset(r * lowrank),
            lowrank,
            inv_hc,
        )
    sync_hvx_threads(UInt32(tid))
    comptime if stamp_base >= 0:
        glm53_stamp(stamp_base + 2)
    comptime if stop <= 5:
        # Stage 5: partial reduce, inject store, silu.
        return

    # UP: stream `s`'s rows of this core, tile by tile, into the gate planes.
    for s in range(tid, hc, nh):
        ls_wait(ls_line(flags, _HCS_F_W + _HCS_LT + s), 1)
        for jt in range(_HCS_UT):
            comptime for m in range(1, HCS_PASS_ROWS + 1):
                if rows == m and (dbg & HCS_DBG_NO_GEMV) == 0:
                    _hcs_gemv_tile[m, True](
                        U8Ptr(
                            unsafe_from_address=Int(upp)
                            + (s * HCS_COLS + jt * _TILE_ROWS) * 2
                        ),
                        hc * HCS_COLS,
                        acc,
                        U8Ptr(
                            unsafe_from_address=site_base
                            + HCS_DOWN_BYTES
                            + (s * _HCS_UT + jt) * _HCS_UCH * MX8_CHUNK_BYTES
                        ),
                        I32Ptr(unsafe_from_address=Int(lowa)),
                        _HCS_LOWA // 2,
                        _HCS_UCH,
                    )
    sync_hvx_threads(UInt32(tid))
    comptime if stamp_base >= 0:
        glm53_stamp(stamp_base + 3)
    comptime if stop <= 6:
        # Stage 6: UP GEMV loop.
        return

    # Mix this core's columns and store them.
    var h_mix: UInt32 = 0
    for r in range(tid, rows, nh):
        _hc_mix_cols(
            mix.unsafe_offset(r * HCS_COLS),
            upp.unsafe_offset(r * hc * HCS_COLS),
            nb.unsafe_offset(r * hc * HCS_COLS),
            1,
            hc,
            HCS_COLS,
            inv_hc,
        )
        # Row stores stay in flight; the last one's handle covers them all.
        var last_row = r + nh >= rows
        h_mix = DMAOps.submit_linear_burst(
            UInt32(tid),
            mix.unsafe_offset(r * HCS_COLS).unsafe_bitcast[UInt8](),
            HCS_COLS * 2,
            x.unsafe_offset(r * hidden + core * HCS_COLS).unsafe_bitcast[
                UInt8
            ](),
            last_row,
        )
    if tid < rows:
        _ = DMAOps.wait(h_mix)


@always_inline
def _hcs_pass[
    num_cores: Int,
    eps: Float32,
    site: Int,
    stamp_base: Int,
    dbg: Int,
    prefetched: Bool,
    stop: Int,
    load_mask: Int,
](
    x: F16Ptr,
    inject: F16Ptr,
    hs: F16Ptr,
    norm_w: F16Ptr,
    w_down: U8Ptr,
    w_up: U8Ptr,
    w_inject: F16Ptr,
    rows: Int,
    hidden: Int,
    hc: Int,
    lowrank: Int,
):
    """One pass of `hc_read_decode_stream_body` over `rows <= HCS_PASS_ROWS`
    rows, ending with the one global barrier; `x`, `inject`, `hs` point at the
    pass's first row. With `prefetched` the weights are in the landing area."""
    comptime assert (
        _HCS_O_END <= NORMED_SLOT_BYTES
    ), "the streaming read's scratch exceeds NORMED_SLOT"
    comptime assert site == HCS_SLOT, "not the landing area"
    debug_assert(
        rows <= HCS_PASS_ROWS
        and hidden == _HIDDEN
        and hc == _HC
        and lowrank == _LOWRANK
        and min(num_cores, Int(npu_num_cores())) == DRAGONFLY_NUM_CORES,
        "the streaming HC read is sized for the Qwen3.8 shapes at 16 cores",
    )
    var tid = Int(npu_thread_idx())
    if tid == 0:
        ls_reset(_hcs_vt[LOW_SLOT]() + _HCS_FLAGS_AT, _HCS_F_LINES)
    mc_init(McCtx.make(_hcs_ptr[LOW_SLOT]()))
    core_barrier()
    if tid < num_hvx_threads():
        _hcs_hvx_role[num_cores, eps, site, stamp_base, dbg, stop, load_mask](
            x, inject, rows, hidden, hc, lowrank
        )
    elif tid == dma_thread_id():
        _hcs_dma_role[site, stamp_base, dbg, prefetched, stop, load_mask](
            hs, norm_w, w_down, w_up, w_inject, rows, hidden, hc, lowrank
        )
    global_barrier[num_cores]()


@always_inline
def hc_read_decode_stream_body[
    num_cores: Int,
    eps: Float32,
    site: Int = HCS_SLOT,
    stamp_base: Int = -1,
    dbg: Int = 0,
    prefetched: Bool = False,
    stop: Int = 99,
    load_mask: Int = 0xFF,
](
    x: F16Ptr,
    inject: F16Ptr,
    hs: F16Ptr,
    norm_w: F16Ptr,
    w_down: U8Ptr,
    w_up: U8Ptr,
    w_inject: F16Ptr,
    rows: Int,
    hidden: Int,
    hc: Int,
    lowrank: Int,
):
    """`hc_read_decode_body`'s MXFP8 arm, column-sliced and streamed (see the
    section comment), `rows <= HCS_MAX_ROWS`."""
    debug_assert(rows <= HCS_MAX_ROWS, "more rows than the stream read takes")
    var first = min(rows, HCS_PASS_ROWS)
    _hcs_pass[
        num_cores, eps, site, stamp_base, dbg, prefetched, stop, load_mask
    ](
        x,
        inject,
        hs,
        norm_w,
        w_down,
        w_up,
        w_inject,
        first,
        hidden,
        hc,
        lowrank,
    )
    # Weights stay in the landing area; only the activations are redone.
    # Unstamped: its time lands in the caller's read stage (stage order).
    var done = first
    while done < rows:
        var n = min(HCS_PASS_ROWS, rows - done)
        _hcs_pass[num_cores, eps, site, -1, dbg, True, stop, load_mask](
            x.unsafe_offset(done * hidden),
            inject.unsafe_offset(done * hc),
            hs.unsafe_offset(done * hc * hidden),
            norm_w,
            w_down,
            w_up,
            w_inject,
            n,
            hidden,
            hc,
            lowrank,
        )
        done += n


@fieldwise_init
struct HcsPrefetch(TrivialRegisterPassable):
    """Whether `hcs_prefetch_begin` issued this core's `W_down` tiles and `W_up`
    stream slices; their handles are in VTCM (`_hcs_handles`)."""

    var issued: Bool

    @staticmethod
    @always_inline
    def none() -> Self:
        """No prefetch in flight."""
        return Self(False)


@inline(.never)
def hcs_prefetch_begin[
    site: Int = HCS_SLOT
](w_down: U8Ptr, w_up: U8Ptr, rows: Int, hidden: Int) -> HcsPrefetch:
    """DMA thread: starts this core's slices of `W_down` and `W_up` into the
    landing area, for a following `hc_read_decode_stream_body[prefetched]`
    (site B, during the mixer's allreduce)."""
    if Int(npu_thread_idx()) != dma_thread_id() or rows > HCS_MAX_ROWS:
        return HcsPrefetch.none()
    comptime assert site == HCS_SLOT, "not the landing area"
    var t = UInt32(dma_thread_id())
    var core = Int(npu_core_idx())
    var site_base = _hcs_vt[site]()
    var kslice = core * HCS_K_SLICE
    var hh = _hcs_handles()
    var down_tile = (_HC * hidden // _CHUNK_K) * MX8_CHUNK_BYTES
    var own_down = (kslice // _CHUNK_K) * MX8_CHUNK_BYTES
    var up_tile = _HCS_UCH * MX8_CHUNK_BYTES
    # Copies are one descriptor each; only the last takes a handle (ordered).
    comptime for i in range(_HCS_LT):
        comptime for q in range(_HCS_DPIECES):
            _ = DMAOps.submit_linear(
                t,
                U8Ptr(
                    unsafe_from_address=Int(w_down)
                    + i * down_tile
                    + own_down
                    + q * _HCS_PIECE
                ),
                UInt32(
                    min(
                        _HCS_PIECE,
                        _HCS_DCH * MX8_CHUNK_BYTES - q * _HCS_PIECE,
                    )
                ),
                U8Ptr(
                    unsafe_from_address=site_base
                    + i * _HCS_DCH * MX8_CHUNK_BYTES
                    + q * _HCS_PIECE
                ),
                False,
                0,
            )
    comptime for s in range(_HC):
        var tile0 = s * (hidden // _TILE_ROWS) + core * _HCS_UT
        comptime for q in range(_HCS_UPIECES):
            comptime last = s == _HC - 1 and q == _HCS_UPIECES - 1
            var h = DMAOps.submit_linear_burst(
                t,
                U8Ptr(
                    unsafe_from_address=Int(w_up)
                    + tile0 * up_tile
                    + q * _HCS_PIECE
                ),
                min(_HCS_PIECE, _HCS_UT * up_tile - q * _HCS_PIECE),
                U8Ptr(
                    unsafe_from_address=site_base
                    + HCS_DOWN_BYTES
                    + s * _HCS_UT * up_tile
                    + q * _HCS_PIECE
                ),
                last,
            )
            comptime if last:
                hh.unsafe_store(0, h)
    return HcsPrefetch(True)


@inline(.never)
def hcs_prefetch_wait(pf: HcsPrefetch):
    """DMA thread: waits every handle of `hcs_prefetch_begin`, each on the
    thread that issued it. Other threads, and a prefetch that issued nothing,
    return at once."""
    if Int(npu_thread_idx()) != dma_thread_id() or not pf.issued:
        return
    var hh = _hcs_handles()
    _ = DMAOps.wait(hh.unsafe_load(0))
