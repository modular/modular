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
"""Gated DeltaNet recurrence, chunked: `recurrence.mojo`'s rule on the chunked
walk of `glm53/kda_chunk.mojo`."""

from std.memory import bitcast

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.hmx import HMX_ALIGNMENT, hmx_matmul_bias_init_16b
from qaic_max.sync import sync_threads
from qaic_max.target import (
    npu_core_idx,
    npu_thread_idx,
    NPU_NUM_THREADS,
)
from qaic_max.vtcm import VTCMAllocator
from std.math import iota

from ..glm53.common import rsqrt_f32
from ..glm53.kda_chunk import (
    BLOCK_CHUNKS,
    BLOCK_TOKENS,
    CHUNK,
    F32x32,
    F32xC,
    F32xD,
    HEAD_DIM,
    HMX_THREAD,
    HVX_WORKERS,
    ITEM_COLS,
    KA,
    THREAD_MASK,
    WALK_THREADS,
    _alloc,
    _Buffers,
    _bytes,
    _chunk_solve,
    _ITEM_BYTES,
    _KET_ELEMS,
    _ld,
    _OFF_AB,
    _OFF_BETA,
    _OFF_G,
    _OFF_KD,
    _OFF_KI,
    _OFF_KN,
    _OFF_P,
    _OFF_PART,
    _OFF_QD,
    _OFF_QN,
    _OFF_UV,
    _OFF_W,
    _ROW_BYTES,
    _SCRATCH,
    _st,
    _state_layout,
    _UVD_ELEMS,
    _walk_step,
    _WP_ELEMS,
)
from ..glm53.layer_trace import _read_utimer
from ..glm53.mhc import _widen_f16
from ..softmax.exp import exp_approx_fp32, rcp_approx_fp32
from ..utils import DRAGONFLY_NUM_CORES, read_cycle_counter
from qaic_max.dma import DMAOps
from ..attention.msa_indexer_ops import hmx_mm
from .recurrence import RECURRENCE_EPS

comptime _F16_BYTES: Int = 2
comptime _MAX_VALUE_HEADS: Int = 32
"""Decay and beta of a chunk are widened into one scratch region."""
comptime _DECAY_FLOOR: Float32 = 1e-30
comptime _LN2: Float32 = 0.6931471805599453
comptime _BETA_OFF: Int = 1024
"""Offset of the widened beta in the widen scratch (`_OFF_W` region)."""

# Stage stamps (`stamp=True` bodies only): one UInt64 line per thread, the
# cycles spent in each stage, then total cycles, total UTIMER ticks, last read.
comptime STAGE_NAMES = (
    "state_in dma_in widen norms decay ab_dots solve prep_wait walk_step"
    " walk_wait hmx_a hmx_b hmx_wait final_walk final_wait out_cast out_wait"
    " out_dma state_out"
)
comptime STAGE_COUNT: Int = 19
comptime STAGE_WORDS: Int = STAGE_COUNT + 3
comptime _ST_TOTAL: Int = STAGE_COUNT
comptime _ST_TICKS: Int = STAGE_COUNT + 1
comptime _ST_LAST: Int = STAGE_COUNT + 2
comptime _ST_STATE_IN: Int = 0
comptime _ST_DMA_IN: Int = 1
comptime _ST_WIDEN: Int = 2
comptime _ST_NORMS: Int = 3
comptime _ST_DECAY: Int = 4
comptime _ST_AB: Int = 5
comptime _ST_SOLVE: Int = 6
comptime _ST_PREP_WAIT: Int = 7
comptime _ST_WALK: Int = 8
comptime _ST_WALK_WAIT: Int = 9
comptime _ST_HMX_A: Int = 10
comptime _ST_HMX_B: Int = 11
comptime _ST_HMX_WAIT: Int = 12
comptime _ST_FINAL: Int = 13
comptime _ST_FINAL_WAIT: Int = 14
comptime _ST_CAST: Int = 15
comptime _ST_CAST_WAIT: Int = 16
comptime _ST_OUT_DMA: Int = 17
comptime _ST_STATE_OUT: Int = 18

comptime _StageAcc = Pointer[UInt64, MutUnsafeUntrackedOrigin]
comptime StageOut = Pointer[UInt64, MutUnsafeAnyOrigin]
comptime _UNUSED_ADDR = 128
"""Placeholder for the stamp pointers when stamps are compiled out; never
dereferenced then (a null `Pointer` does not compile)."""


@always_inline
def _mark[stamp: Bool](acc: _StageAcc, stage: Int):
    """Adds the cycles since this thread's last mark to `stage`."""
    comptime if stamp:
        var line = acc.unsafe_offset(Int(npu_thread_idx()) * STAGE_WORDS)
        var now = read_cycle_counter()
        line.unsafe_store(
            stage, line.unsafe_load(stage) + now - line.unsafe_load(_ST_LAST)
        )
        line.unsafe_store(_ST_LAST, now)


@always_inline
def _stage_begin[stamp: Bool](acc: _StageAcc):
    comptime if stamp:
        var line = acc.unsafe_offset(Int(npu_thread_idx()) * STAGE_WORDS)
        for z in range(STAGE_WORDS):
            line.unsafe_store(z, UInt64(0))
        var now = read_cycle_counter()
        line.unsafe_store(_ST_TOTAL, now)
        line.unsafe_store(_ST_TICKS, _read_utimer())
        line.unsafe_store(_ST_LAST, now)


@always_inline
def _stage_end[stamp: Bool](acc: _StageAcc, stage_dst: StageOut):
    comptime if stamp:
        var line = acc.unsafe_offset(Int(npu_thread_idx()) * STAGE_WORDS)
        line.unsafe_store(
            _ST_TOTAL, read_cycle_counter() - line.unsafe_load(_ST_TOTAL)
        )
        line.unsafe_store(
            _ST_TICKS, _read_utimer() - line.unsafe_load(_ST_TICKS)
        )
        var dst = stage_dst.unsafe_offset(
            (Int(npu_core_idx()) * NPU_NUM_THREADS + Int(npu_thread_idx()))
            * STAGE_WORDS
        )
        for z in range(STAGE_WORDS):
            dst.unsafe_store(z, line.unsafe_load(z))


@fieldwise_init
struct _Stage(TrivialRegisterPassable):
    """The fp16 VTCM blocks of one NSP, beside kda_chunk's buffers."""

    var q: Pointer[Float16, MutUnsafeUntrackedOrigin]
    """Block of the key head's q, `[BLOCK_TOKENS, HEAD_DIM]`."""
    var k: Pointer[Float16, MutUnsafeUntrackedOrigin]
    var v: Pointer[Float16, MutUnsafeUntrackedOrigin]
    """Block of v, `[BLOCK_TOKENS, ITEM_COLS]`."""
    var decay: Pointer[Float16, MutUnsafeUntrackedOrigin]
    """Block of decay, `[BLOCK_TOKENS, nv]`, 64 elements of slack."""
    var beta: Pointer[Float16, MutUnsafeUntrackedOrigin]
    var out: Pointer[Float16, MutUnsafeUntrackedOrigin]
    """Block of outputs, `[BLOCK_TOKENS, ITEM_COLS]`."""


@inline(.always)
def _row16(p: Pointer[Float16, MutUnsafeUntrackedOrigin], off: Int) -> F32xD:
    """128 fp16 elements at `off` widened exactly."""
    return _widen_f16(p.unsafe_load[width=64, alignment=128](off)).join(
        _widen_f16(p.unsafe_load[width=64, alignment=128](off + 64))
    )


@inline(.always)
def _log_f32(x: F32x32) -> F32x32:
    """`ln(x)` for positive normal `x`: exponent split, then
    `2 atanh((m - 1) / (m + 1))` with m in [sqrt(1/2), sqrt(2))."""
    var xi = bitcast[DType.int32, 32](x)
    var e = (xi >> SIMD[DType.int32, 32](23)) - SIMD[DType.int32, 32](127)
    var m = bitcast[DType.float32, 32](
        (xi & SIMD[DType.int32, 32](0x7FFFFF))
        | SIMD[DType.int32, 32](0x3F800000)
    )
    var big = m.gt(F32x32(1.4142135))
    m = big.select(m * 0.5, m)
    var ef = (
        e + big.select(SIMD[DType.int32, 32](1), SIMD[DType.int32, 32](0))
    ).cast[DType.float32]()
    var s = (m - 1.0) * rcp_approx_fp32(m + 1.0)
    var s2 = s * s
    var series = s * (
        1.0 + s2 * (1.0 / 3.0 + s2 * (1.0 / 5.0 + s2 * (1.0 / 7.0)))
    )
    return 2.0 * series + ef * _LN2


comptime U32x16 = SIMD[DType.uint32, 16]
comptime _WordPtr = Pointer[UInt32, MutUnsafeUntrackedOrigin]


@inline(.always)
def _shuffle_rows(lo: U32x16, hi: U32x16, dst: _WordPtr, row: Int):
    """Interleaves two 16-word rows and writes the halves as rows `row` and
    `row + 1` of 32 words each (upper 16 words zero), whole vectors only."""
    var x = lo.interleave(hi)
    dst.unsafe_store[alignment=128](row * 32, x.slice[16]().join(U32x16(0)))
    dst.unsafe_store[alignment=128](
        (row + 1) * 32, x.slice[16, offset=16]().join(U32x16(0))
    )


@inline(.always)
def _shuffle_first[block: Int](kw: _WordPtr, dst: _WordPtr):
    """Stage one of the 16 x 16 word transpose of key-pair block `block`:
    row `i` (token) with row `i + 8`, from the 64-word rows of `kw`."""
    comptime for i in range(8):
        var a = kw.unsafe_load[width=64, alignment=128](i * 64)
        var b = kw.unsafe_load[width=64, alignment=128]((i + 8) * 64)
        _shuffle_rows(
            a.slice[16, offset=16 * block](),
            b.slice[16, offset=16 * block](),
            dst,
            2 * i,
        )


@inline(.always)
def _shuffle_stage(src: _WordPtr, dst: _WordPtr):
    """Stages two to four: rows of 32 words, the first 16 hold data."""
    comptime for i in range(8):
        var a = src.unsafe_load[width=32, alignment=128](i * 32)
        var b = src.unsafe_load[width=32, alignment=128]((i + 8) * 32)
        _shuffle_rows(a.slice[16](), b.slice[16](), dst, 2 * i)


@__llvm_metadata(`llvm.hexagon_hvx`)
def _gdn_prepare[
    stamp: Bool
](
    acc: _StageAcc,
    buf: _Buffers,
    st: _Stage,
    thread_id: Int,
    chunk: Int,
    length: Int,
    head: Int,
    num_heads: Int,
):
    """Builds chunk `chunk`'s HMX operands and `exp(G_last)` from the block."""
    var sc = buf.scratch.unsafe_offset(thread_id * _SCRATCH)
    var g = sc.unsafe_offset(_OFF_G)
    var kn = sc.unsafe_offset(_OFF_KN)
    var qn = sc.unsafe_offset(_OFF_QN)
    var kd = sc.unsafe_offset(_OFF_KD)
    var qd = sc.unsafe_offset(_OFF_QD)
    var uv = sc.unsafe_offset(_OFF_UV)
    var ab = sc.unsafe_offset(_OFF_AB)
    var beta = sc.unsafe_offset(_OFF_BETA)
    var part = sc.unsafe_offset(_OFF_PART)
    var wide = sc.unsafe_offset(_OFF_W)
    var picked = sc.unsafe_offset(_OFF_KI)
    # `g` holds, as scalars: G[0..15] then G twice in 32 lanes at 32, exp(G)
    # at 64 and exp(G_last - G) at 96.
    var g_dup = g.unsafe_offset(32)
    var e_cum = g.unsafe_offset(64)
    var e_tail = g.unsafe_offset(96)

    var t0 = chunk * CHUNK
    # Widen the chunk's decay and beta (16 * num_heads fp16 each, from the
    # block's first token), then pick this head's column.
    var first = t0 * num_heads
    for z in range(0, CHUNK * num_heads, 64):
        _st(
            wide,
            z,
            _widen_f16(st.decay.unsafe_load[width=64](first + z)),
        )
        _st(
            wide,
            _BETA_OFF + z,
            _widen_f16(st.beta.unsafe_load[width=64](first + z)),
        )
    for i in range(CHUNK):
        var live = i < length
        picked.unsafe_store(
            i,
            max(
                wide.unsafe_load(i * num_heads + head), _DECAY_FLOOR
            ) if live else Float32(1.0),
        )
        picked.unsafe_store(
            CHUNK + i,
            wide.unsafe_load(
                _BETA_OFF + i * num_heads + head
            ) if live else Float32(0.0),
        )
    var log_decay = _log_f32(_ld[32](picked, 0))
    _st(picked, 32, log_decay)

    var g_run = Float32(0.0)
    for i in range(CHUNK):
        g_run += picked.unsafe_load(32 + i)
        g.unsafe_store(i, g_run)
        beta.unsafe_store(i, picked.unsafe_load(CHUNK + i))
        beta.unsafe_store(CHUNK + i, picked.unsafe_load(CHUNK + i))
    var lane = iota[DType.int32, 32]()
    var col = lane & 15
    for i in range(CHUNK):
        g_dup.unsafe_store(i, g.unsafe_load(i))
        g_dup.unsafe_store(CHUNK + i, g.unsafe_load(i))
    var g_lane = _ld[32](g_dup, 0)
    var lo = SIMD[DType.float32, 32](-80.0)
    var g_last = F32x32(g_run)
    _st(e_cum, 0, exp_approx_fp32(max(g_lane, lo)))
    _st(e_tail, 0, exp_approx_fp32(max(g_last - g_lane, lo)))
    _st(
        buf.glast,
        chunk * HEAD_DIM,
        exp_approx_fp32(F32xD(max(g_run, Float32(-80.0)))),
    )

    _mark[stamp](acc, _ST_WIDEN)
    # Norms and v rows (GPU phases A to C).
    for i in range(CHUNK):
        if i < length:
            var kv = _row16(st.k, (t0 + i) * HEAD_DIM)
            var qv = _row16(st.q, (t0 + i) * HEAD_DIM)
            var kv_inv = rsqrt_f32((kv * kv).reduce_add() + RECURRENCE_EPS)
            _st(kn, i * HEAD_DIM, kv * kv_inv)
            var qv_inv = rsqrt_f32((qv * qv).reduce_add() + RECURRENCE_EPS)
            _st(qn, i * HEAD_DIM, qv * qv_inv)
            _st(
                uv,
                i * ITEM_COLS,
                _widen_f16(
                    st.v.unsafe_load[width=64, alignment=128](
                        (t0 + i) * ITEM_COLS
                    )
                ),
            )
        else:
            _st(kn, i * HEAD_DIM, F32xD(0.0))
            _st(qn, i * HEAD_DIM, F32xD(0.0))
            _st(uv, i * ITEM_COLS, F32xC(0.0))

    _mark[stamp](acc, _ST_NORMS)
    # Decay apply; -KE^T goes to its crouton by a 16 x 16 word transpose per
    # 16 key pairs (four perfect-shuffle stages), no scalar scatter.
    var ket_words = buf.ket.unsafe_offset(chunk * _KET_ELEMS).unsafe_bitcast[
        UInt32
    ]()
    var kw = sc.unsafe_offset(_OFF_P).unsafe_bitcast[UInt32]()
    var t1 = kw.unsafe_offset(CHUNK * HEAD_DIM // 2)
    var t2 = t1.unsafe_offset(CHUNK * 32)
    for i in range(CHUNK):
        var kni = _ld[HEAD_DIM](kn, i * HEAD_DIM)
        var e = e_cum.unsafe_load(i)
        _st(kd, i * HEAD_DIM, kni * e)
        _st(qd, i * HEAD_DIM, _ld[HEAD_DIM](qn, i * HEAD_DIM) * e)
        var ke = kni * (e_tail.unsafe_load(i) * -beta.unsafe_load(i))
        kw.unsafe_store[alignment=128](
            i * (HEAD_DIM // 2),
            bitcast[DType.uint32, HEAD_DIM // 2](ke.cast[DType.float16]()),
        )
    comptime for jb in range(HEAD_DIM // 32):
        _shuffle_first[jb](kw, t1)
        _shuffle_stage(t1, t2)
        _shuffle_stage(t2, t1)
        _shuffle_stage(t1, ket_words.unsafe_offset(jb * 512))

    _mark[stamp](acc, _ST_DECAY)
    # A and B, one row i per pass: lanes 0-15 hold B[i, :], lanes 16-31
    # A[i, :]; the 32 dot products reduce together as in kda_chunk.
    var beta_pair = _ld[32](beta, 0)
    for i in range(CHUNK):
        var qni = _ld[HEAD_DIM](qn, i * HEAD_DIM)
        var kni = _ld[HEAD_DIM](kn, i * HEAD_DIM)
        # Columns past the diagonal are masked below, so skip their products.
        comptime for j in range(CHUNK):
            if j <= i:
                var knj = _ld[HEAD_DIM](kn, j * HEAD_DIM)
                _st(part, j * 32, (qni * knj).reduce_add[32]())
                _st(part, (CHUNK + j) * 32, (kni * knj).reduce_add[32]())
            else:
                _st(part, j * 32, F32x32(0.0))
                _st(part, (CHUNK + j) * 32, F32x32(0.0))
        comptime for level in range(5):
            comptime n = 32 >> level
            comptime for m in range(n // 2):
                var pair = (
                    _ld[32](part, 2 * m * 32)
                    .join(_ld[32](part, (2 * m + 1) * 32))
                    .deinterleave()
                )
                _st(part, m * 32, pair[0] + pair[1])
        var row = SIMD[DType.int32, 32](Int32(i))
        var keep = (lane.lt(SIMD[DType.int32, 32](16)) & col.le(row)) | (
            lane.ge(SIMD[DType.int32, 32](16)) & col.lt(row)
        )
        var arg = min(F32x32(g.unsafe_load(i)) - g_lane, F32x32(0.0))
        var factor = exp_approx_fp32(max(arg, lo))
        _st(
            ab,
            i * 32,
            keep.select(_ld[32](part, 0) * beta_pair * factor, F32x32(0.0)),
        )

    _mark[stamp](acc, _ST_AB)
    _chunk_solve(buf, thread_id, chunk)
    _mark[stamp](acc, _ST_SOLVE)


@inline(.never)
def gdn_chunk_body[
    num_cores: Int, stamp: Bool = False
](
    recurrence_output: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_conv_output: Pointer[Float16, MutUnsafeAnyOrigin],
    decay_per_token: Pointer[Float16, MutUnsafeAnyOrigin],
    beta_per_token: Pointer[Float16, MutUnsafeAnyOrigin],
    recurrent_state: Pointer[Float32, MutUnsafeAnyOrigin],
    slot_idx: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    num_value_heads: Int,
    num_key_heads: Int,
    key_dim: Int,
    conv_dim: Int,
    stage_out: StageOut = StageOut(unsafe_from_address=_UNUSED_ADDR),
):
    """One NSP's work items over every sequence; operands as
    `gated_delta_recurrence_fwd_npu` with `KD = VD = 128`, fp16 activations
    and an fp32 pool."""
    comptime assert (
        HVX_WORKERS >= WALK_THREADS
    ), "the walk gives each of its HVX threads one 32-row key block"
    var core = Int(npu_core_idx())
    var tid = UInt32(npu_thread_idx())
    var is_hvx = Int(tid) < HVX_WORKERS
    var is_walker = Int(tid) < WALK_THREADS
    var is_hmx = tid == HMX_THREAD

    var nv = num_value_heads
    var group = nv // num_key_heads
    var num_items = nv * (HEAD_DIM // ITEM_COLS)
    if core >= num_items or (THREAD_MASK >> Int(tid)) & 1 == 0:
        return

    var vtcm = VTCMAllocator()
    # The HMX bias init writes at the VTCM base.
    _ = vtcm.alloc[UInt8, HMX_ALIGNMENT](HMX_ALIGNMENT)
    var state = _alloc[Float32](vtcm, HEAD_DIM * ITEM_COLS)
    var buf = _Buffers(
        q=state,
        k=state,
        gate=state,
        v=state,
        beta=state,
        decay_rate=state,
        dt_bias=state,
        wp=_alloc[Float16, HMX_ALIGNMENT](vtcm, BLOCK_CHUNKS * _WP_ELEMS),
        ket=_alloc[Float16, HMX_ALIGNMENT](vtcm, BLOCK_CHUNKS * _KET_ELEMS),
        uvd=_alloc[Float16, HMX_ALIGNMENT](vtcm, BLOCK_CHUNKS * _UVD_ELEMS),
        glast=_alloc[Float32](vtcm, BLOCK_CHUNKS * HEAD_DIM),
        scratch=_alloc[Float32](vtcm, HVX_WORKERS * _SCRATCH),
        state=state,
        state_rm=_alloc[Float32](vtcm, HEAD_DIM * ITEM_COLS),
        rhs_a=_alloc[Float16, HMX_ALIGNMENT](vtcm, KA * ITEM_COLS),
        out_a=_alloc[Float16, HMX_ALIGNMENT](vtcm, 32 * ITEM_COLS),
        out_b=_alloc[Float16, HMX_ALIGNMENT](vtcm, HEAD_DIM * ITEM_COLS),
        out_rows=_alloc[Float32](vtcm, BLOCK_TOKENS * ITEM_COLS),
    )
    var st = _Stage(
        q=_alloc[Float16](vtcm, BLOCK_TOKENS * HEAD_DIM),
        k=_alloc[Float16](vtcm, BLOCK_TOKENS * HEAD_DIM),
        v=_alloc[Float16](vtcm, BLOCK_TOKENS * ITEM_COLS),
        decay=_alloc[Float16](vtcm, BLOCK_TOKENS * nv + 64),
        beta=_alloc[Float16](vtcm, BLOCK_TOKENS * nv + 64),
        out=_alloc[Float16](vtcm, BLOCK_TOKENS * ITEM_COLS),
    )

    var acc = _StageAcc(unsafe_from_address=_UNUSED_ADDR)
    comptime if stamp:
        acc = _alloc[UInt64](vtcm, NPU_NUM_THREADS * STAGE_WORDS)
    _stage_begin[stamp](acc)
    var conv_row_bytes = conv_dim * _F16_BYTES
    var out_row_bytes = nv * HEAD_DIM * _F16_BYTES
    if is_hmx:
        _ = hmx_matmul_bias_init_16b()

    for item in range(core, num_items, num_cores):
        var head = item // (HEAD_DIM // ITEM_COLS)
        var col0 = (item % (HEAD_DIM // ITEM_COLS)) * ITEM_COLS
        var kh = head // group

        for b in range(batch_size):
            var start = Int(row_offsets.unsafe_load(b))
            var end = Int(row_offsets.unsafe_load(b + 1))
            if end <= start:
                continue
            var slot = Int(slot_idx.unsafe_load(b))
            # Key row `r` of this head's state is HEAD_DIM wide.
            var state_ddr = recurrent_state.unsafe_offset(
                (slot * nv + head) * HEAD_DIM * HEAD_DIM + col0
            )
            if is_hmx:
                _ = DMAOps.wait(
                    DMAOps.submit_2d(
                        tid,
                        _bytes(state_ddr),
                        _bytes(buf.state_rm),
                        UInt32(HEAD_DIM),
                        UInt32(_ITEM_BYTES),
                        UInt32(_ITEM_BYTES),
                        UInt32(_ROW_BYTES),
                        0,
                    )
                )
            sync_threads[THREAD_MASK](tid)
            if is_walker:
                _state_layout(buf, Int(tid), True)
            _mark[stamp](acc, _ST_STATE_IN)

            var t0 = start
            while t0 < end:
                var n = min(BLOCK_TOKENS, end - t0)
                var num_chunks = (n + CHUNK - 1) // CHUNK
                var qkv_off = t0 * conv_dim
                if is_hmx:
                    _ = DMAOps.wait(
                        DMAOps.submit_2d(
                            tid,
                            _bytes(
                                qkv_conv_output.unsafe_offset(
                                    qkv_off + kh * HEAD_DIM
                                )
                            ),
                            _bytes(st.q),
                            UInt32(n),
                            UInt32(HEAD_DIM * _F16_BYTES),
                            UInt32(HEAD_DIM * _F16_BYTES),
                            UInt32(conv_row_bytes),
                            0,
                        )
                    )
                    _ = DMAOps.wait(
                        DMAOps.submit_2d(
                            tid,
                            _bytes(
                                qkv_conv_output.unsafe_offset(
                                    qkv_off + key_dim + kh * HEAD_DIM
                                )
                            ),
                            _bytes(st.k),
                            UInt32(n),
                            UInt32(HEAD_DIM * _F16_BYTES),
                            UInt32(HEAD_DIM * _F16_BYTES),
                            UInt32(conv_row_bytes),
                            0,
                        )
                    )
                    _ = DMAOps.wait(
                        DMAOps.submit_2d(
                            tid,
                            _bytes(
                                qkv_conv_output.unsafe_offset(
                                    qkv_off
                                    + 2 * key_dim
                                    + head * HEAD_DIM
                                    + col0
                                )
                            ),
                            _bytes(st.v),
                            UInt32(n),
                            UInt32(ITEM_COLS * _F16_BYTES),
                            UInt32(ITEM_COLS * _F16_BYTES),
                            UInt32(conv_row_bytes),
                            0,
                        )
                    )
                    _ = DMAOps.wait(
                        DMAOps.submit_linear_copy(
                            tid,
                            _bytes(decay_per_token.unsafe_offset(t0 * nv)),
                            n * nv * _F16_BYTES,
                            _bytes(st.decay),
                            0,
                        )
                    )
                    _ = DMAOps.wait(
                        DMAOps.submit_linear_copy(
                            tid,
                            _bytes(beta_per_token.unsafe_offset(t0 * nv)),
                            n * nv * _F16_BYTES,
                            _bytes(st.beta),
                            0,
                        )
                    )
                sync_threads[THREAD_MASK](tid)
                _mark[stamp](acc, _ST_DMA_IN)

                if is_hvx:
                    for c in range(Int(tid), num_chunks, HVX_WORKERS):
                        _gdn_prepare[stamp](
                            acc,
                            buf,
                            st,
                            Int(tid),
                            c,
                            min(CHUNK, n - c * CHUNK),
                            head,
                            nv,
                        )
                sync_threads[THREAD_MASK](tid)
                _mark[stamp](acc, _ST_PREP_WAIT)

                for c in range(num_chunks):
                    if is_walker:
                        _walk_step(
                            buf,
                            Int(tid),
                            c > 0,
                            True,
                            c - 1 if c > 0 else 0,
                            min(CHUNK, n - (c - 1) * CHUNK) if c > 0 else 0,
                            c,
                        )
                    _mark[stamp](acc, _ST_WALK)
                    sync_threads[THREAD_MASK](tid)
                    _mark[stamp](acc, _ST_WALK_WAIT)
                    if is_hmx:
                        hmx_mm(
                            _bytes(buf.out_a),
                            _bytes(buf.wp.unsafe_offset(c * _WP_ELEMS)),
                            _bytes(buf.rhs_a),
                            32,
                            KA,
                            ITEM_COLS,
                        )
                        _mark[stamp](acc, _ST_HMX_A)
                        hmx_mm(
                            _bytes(buf.out_b),
                            _bytes(buf.ket.unsafe_offset(c * _KET_ELEMS)),
                            _bytes(buf.out_a),
                            HEAD_DIM,
                            32,
                            ITEM_COLS,
                        )
                        _mark[stamp](acc, _ST_HMX_B)
                    sync_threads[THREAD_MASK](tid)
                    _mark[stamp](acc, _ST_HMX_WAIT)

                var last = num_chunks - 1
                if is_walker:
                    _walk_step(
                        buf,
                        Int(tid),
                        True,
                        False,
                        last,
                        n - last * CHUNK,
                        0,
                    )
                _mark[stamp](acc, _ST_FINAL)
                sync_threads[THREAD_MASK](tid)
                _mark[stamp](acc, _ST_FINAL_WAIT)
                if is_hvx:
                    for r in range(Int(tid), n, HVX_WORKERS):
                        st.out.unsafe_store[alignment=128](
                            r * ITEM_COLS,
                            _ld[ITEM_COLS](buf.out_rows, r * ITEM_COLS).cast[
                                DType.float16
                            ](),
                        )
                _mark[stamp](acc, _ST_CAST)
                sync_threads[THREAD_MASK](tid)
                _mark[stamp](acc, _ST_CAST_WAIT)
                if is_hmx:
                    _ = DMAOps.wait(
                        DMAOps.submit_2d(
                            tid,
                            _bytes(st.out),
                            _bytes(
                                recurrence_output.unsafe_offset(
                                    t0 * nv * HEAD_DIM + head * HEAD_DIM + col0
                                )
                            ),
                            UInt32(n),
                            UInt32(ITEM_COLS * _F16_BYTES),
                            UInt32(out_row_bytes),
                            UInt32(ITEM_COLS * _F16_BYTES),
                            0,
                        )
                    )
                _mark[stamp](acc, _ST_OUT_DMA)
                t0 += n

            if is_walker:
                _state_layout(buf, Int(tid), False)
            sync_threads[THREAD_MASK](tid)
            if is_hmx:
                _ = DMAOps.wait(
                    DMAOps.submit_2d(
                        tid,
                        _bytes(buf.state_rm),
                        _bytes(state_ddr),
                        UInt32(HEAD_DIM),
                        UInt32(_ITEM_BYTES),
                        UInt32(_ROW_BYTES),
                        UInt32(_ITEM_BYTES),
                        0,
                    )
                )
            sync_threads[THREAD_MASK](tid)
            _mark[stamp](acc, _ST_STATE_OUT)
    _stage_end[stamp](acc, stage_out)


def gdn_chunk_kernel[
    num_cores: Int, stamp: Bool
](
    recurrence_output: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_conv_output: Pointer[Float16, MutUnsafeAnyOrigin],
    decay_per_token: Pointer[Float16, MutUnsafeAnyOrigin],
    beta_per_token: Pointer[Float16, MutUnsafeAnyOrigin],
    recurrent_state: Pointer[Float32, MutUnsafeAnyOrigin],
    slot_idx: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    num_value_heads: Int,
    num_key_heads: Int,
    key_dim: Int,
    conv_dim: Int,
    stage_out: StageOut,
):
    """Launches `gdn_chunk_body`."""
    gdn_chunk_body[num_cores, stamp](
        recurrence_output,
        qkv_conv_output,
        decay_per_token,
        beta_per_token,
        recurrent_state,
        slot_idx,
        row_offsets,
        batch_size,
        num_value_heads,
        num_key_heads,
        key_dim,
        conv_dim,
        stage_out,
    )


def _gdn_chunk_launch[
    stamp: Bool
](
    recurrence_output: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_conv_output: Pointer[Float16, MutUnsafeAnyOrigin],
    decay_per_token: Pointer[Float16, MutUnsafeAnyOrigin],
    beta_per_token: Pointer[Float16, MutUnsafeAnyOrigin],
    recurrent_state: Pointer[Float32, MutUnsafeAnyOrigin],
    slot_idx: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    num_value_heads: Int,
    num_key_heads: Int,
    key_dim: Int,
    conv_dim: Int,
    stage_out: StageOut,
    ctx: DeviceContext,
) raises:
    """Launches `gdn_chunk_kernel` over every core; see `gdn_chunk_body`."""
    if (
        num_key_heads <= 0
        or num_value_heads % num_key_heads != 0
        or num_value_heads > _MAX_VALUE_HEADS
    ):
        raise Error(
            (
                "gdn_chunk: num_value_heads must be a multiple of num_key_heads"
                " and at most "
            ),
            _MAX_VALUE_HEADS,
        )
    comptime func = gdn_chunk_kernel[DRAGONFLY_NUM_CORES, stamp]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=DRAGONFLY_NUM_CORES, core_thread_mask=UInt32(THREAD_MASK)
        ),
        compiled,
        recurrence_output,
        qkv_conv_output,
        decay_per_token,
        beta_per_token,
        recurrent_state,
        slot_idx,
        row_offsets,
        batch_size,
        num_value_heads,
        num_key_heads,
        key_dim,
        conv_dim,
        stage_out,
    )


def gdn_chunk(
    recurrence_output: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_conv_output: Pointer[Float16, MutUnsafeAnyOrigin],
    decay_per_token: Pointer[Float16, MutUnsafeAnyOrigin],
    beta_per_token: Pointer[Float16, MutUnsafeAnyOrigin],
    recurrent_state: Pointer[Float32, MutUnsafeAnyOrigin],
    slot_idx: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    num_value_heads: Int,
    num_key_heads: Int,
    key_dim: Int,
    conv_dim: Int,
    ctx: DeviceContext,
) raises:
    """Launches the chunked recurrence over every core."""
    _gdn_chunk_launch[False](
        recurrence_output,
        qkv_conv_output,
        decay_per_token,
        beta_per_token,
        recurrent_state,
        slot_idx,
        row_offsets,
        batch_size,
        num_value_heads,
        num_key_heads,
        key_dim,
        conv_dim,
        recurrence_output.unsafe_bitcast[UInt64](),  # unread with stamps off
        ctx,
    )


def gdn_chunk_staged(
    recurrence_output: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_conv_output: Pointer[Float16, MutUnsafeAnyOrigin],
    decay_per_token: Pointer[Float16, MutUnsafeAnyOrigin],
    beta_per_token: Pointer[Float16, MutUnsafeAnyOrigin],
    recurrent_state: Pointer[Float32, MutUnsafeAnyOrigin],
    slot_idx: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    num_value_heads: Int,
    num_key_heads: Int,
    key_dim: Int,
    conv_dim: Int,
    stage_out: StageOut,
    ctx: DeviceContext,
) raises:
    """`gdn_chunk` with per-stage cycle counts written to `stage_out`
    (`DRAGONFLY_NUM_CORES * NPU_NUM_THREADS * STAGE_WORDS` UInt64 words)."""
    _gdn_chunk_launch[True](
        recurrence_output,
        qkv_conv_output,
        decay_per_token,
        beta_per_token,
        recurrent_state,
        slot_idx,
        row_offsets,
        batch_size,
        num_value_heads,
        num_key_heads,
        key_dim,
        conv_dim,
        stage_out,
        ctx,
    )
