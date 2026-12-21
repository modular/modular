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
"""`attention.glm53.kda.chunk`: KDA's gated delta rule over a state pool, chunked.

Target: AI100 (aic100): four HVX threads and one HMX thread that also drives
the DMA, per NSP. On aic200 the HMX thread drives the DMA too, and seven of the
eight HVX threads run (`HVX_WORKERS`).

The GPU's prefill path for GLM-5.3-Flash (`kda_chunk` with float32 q/k/v,
`Kernels/lib/kda/chunk_launch.mojo`), which runs the L1/L2/L3 pipeline of
`Kernels/lib/kda/chunk_fwd.mojo` over 16-token chunks. Per chunk and value
head, with G the inclusive cumulative log-decay of the safe gate
(`-5 * sigmoid(decay_rate * (raw_gate + dt_bias))`, with `decay_rate =
exp(A_log)` computed once at weight load), kn and qn the
l2-normalized k and q, and beta the sigmoid of its logits:

```text
KD = kn exp(G)   QD = qn exp(G)   KI = kn exp(-G)
KE[j] = beta_j kn_j exp(G_last - G_j)            glast = exp(G_last)
A[i, j] = beta_j KD_i . KI_j (j < i)    B[i, j] = beta_j QD_i . KI_j (j <= i)
W = (I + A)^-1 KD   Uv = (I + A)^-1 V   P = s (QD - B W)   d = s B Uv
Ucorr = Uv - W S    O = P S + d          S <- glast S + KE^T Ucorr
```

with s = 1/sqrt(head_dim). Everything up to `d` is state independent and
runs on the HVX threads in fp32, one chunk per thread. The chunk walk runs
the two state products on HMX, fp16 operands and fp16 results:

```text
call A: [W; P | sel] (32 x 160) @ [S; Uv; d] (160 x 64) = [-Ucorr; O]
call B: -KE^T (128 x 32) @ (call A's result)            = KE^T Ucorr
```

`sel` is -1 on rows 0-15 and +1 on rows 16-31 of its diagonal; columns 16-31
of `-KE^T` are zero, so the O rows of call A's result drop out of call B.
The HVX threads keep the state in fp32 and apply `glast S + KE^T Ucorr`
between chunks. A/B stay on HVX in fp32 because their factorized operands
span exp(+-80) inside a chunk, past fp16's range; the GPU rules fp16 out for
the same GEMM (`chunk_fwd.mojo`, Phase D).

Each NSP owns one (head, 64 value columns) work item, as K2 splits the
columns; value columns are independent in the state products, and the
state-independent part is per head, so both NSPs of a head compute it.
Sequences run block by block, `BLOCK_CHUNKS` chunks of inputs in VTCM at a
time, and the state stays in VTCM, fp32, from pool row to pool row.

Buffer layouts are HMX croutons (32 x 32 fp16 tiles, 1024 elements; inside
a tile, element (row, col) sits at `(row // 2) * 64 + 2 * col + row % 2`):
a left operand [M, K] orders tiles row-block major, a right operand [K, N]
column-block major, a result [M, N] row-block major. A 32-row result is
therefore already a right operand, which is how call A feeds call B.
"""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable

from std.math import iota
from std.sys import size_of

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.hmx import HMX_ALIGNMENT, hmx_matmul_bias_init_16b
from qaic_max.sync import sync_threads
from qaic_max.target import (
    hmx_thread_id,
    npu_core_idx,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from .._device import DRAGONFLY
from ..attention.msa_indexer_ops import hmx_mm
from ..softmax.exp import exp_approx_fp32, rcp_approx_fp32
from ..utils import DRAGONFLY_NUM_CORES, DRAGONFLY_VTCM_BYTES, HVX_BESIDE_HMX
from qaic_max.dma import DMAOps
from .common import largest_power_of_two_within, rsqrt_f32
from .kda_recurrence import GATE_LOWER_BOUND, L2NORM_EPS
from .mhc import _widen_f16

comptime CHUNK: Int = 16
"""Tokens per chunk, the GPU's `CHUNK_SIZE`."""

comptime HEAD_DIM: Int = 128
"""Key and value head width; the only one this op is built for."""

comptime ITEM_COLS: Int = 64
"""Value columns per work item: two items per head."""

comptime BLOCK_CHUNKS: Int = largest_power_of_two_within(
    DRAGONFLY_VTCM_BYTES // 2, _CHUNK_BYTES
)
"""Chunks whose inputs and workspace are resident in VTCM at a time: as many
as fit half of it (64 on aic100, 128 on aic200). The state, the operands of
the walk and the scratch take the rest."""

comptime BLOCK_TOKENS: Int = BLOCK_CHUNKS * CHUNK

comptime KA: Int = HEAD_DIM + 2 * CHUNK
"""Call A's contraction: the state's key rows, then the Uv and d rows."""

comptime TILE: Int = 1024
"""Elements in one 32 x 32 crouton tile."""

comptime QUERY_SCALE: Float32 = 0.08838834764831845
"""1/sqrt(128), rounded once from float64."""

comptime HMX_THREAD: UInt32 = UInt32(hmx_thread_id())

comptime WALK_THREADS: Int = HEAD_DIM // 32
"""HVX threads in the chunk walk, one per 32-row key block of the state."""

comptime HVX_WORKERS: Int = HVX_BESIDE_HMX
"""HVX threads that run: as many as may run beside the active HMX thread."""

comptime THREAD_MASK: Int = ((1 << HVX_WORKERS) - 1) | (1 << Int(HMX_THREAD))
"""The launched threads, which every barrier counts: the HVX workers and the
HMX thread. On aic100 that is every thread of the NSP."""

comptime F32x32 = SIMD[DType.float32, 32]
comptime F32x64 = SIMD[DType.float32, 64]
comptime F32xD = SIMD[DType.float32, HEAD_DIM]
comptime F32xC = SIMD[DType.float32, ITEM_COLS]
comptime F16x64 = SIMD[DType.float16, 64]

# Per-chunk workspace strides, in elements.
comptime _WP_ELEMS: Int = 32 * KA
comptime _KET_ELEMS: Int = HEAD_DIM * 32
comptime _UVD_ELEMS: Int = 32 * ITEM_COLS

# L1 scratch per HVX thread, in fp32 elements.
comptime _ROWS_D: Int = CHUNK * HEAD_DIM
comptime _ROWS_C: Int = CHUNK * ITEM_COLS
comptime _OFF_G: Int = 0
comptime _OFF_KN: Int = _OFF_G + _ROWS_D
comptime _OFF_QN: Int = _OFF_KN + _ROWS_D
comptime _OFF_KD: Int = _OFF_QN + _ROWS_D
comptime _OFF_QD: Int = _OFF_KD + _ROWS_D
comptime _OFF_KI: Int = _OFF_QD + _ROWS_D
comptime _OFF_W: Int = _OFF_KI + _ROWS_D
comptime _OFF_P: Int = _OFF_W + _ROWS_D
comptime _OFF_UV: Int = _OFF_P + _ROWS_D
comptime _OFF_D: Int = _OFF_UV + _ROWS_C
comptime _OFF_AB: Int = _OFF_D + _ROWS_C
comptime _OFF_BETA: Int = _OFF_AB + CHUNK * 32
comptime _OFF_PART: Int = _OFF_BETA + 32
comptime _OFF_KEROW: Int = _OFF_PART + 32 * 32
comptime _SCRATCH: Int = _OFF_KEROW + HEAD_DIM

comptime _F32_BYTES: Int = 4
comptime _ROW_BYTES: Int = HEAD_DIM * _F32_BYTES
comptime _ITEM_BYTES: Int = ITEM_COLS * _F32_BYTES
comptime _F16_BYTES: Int = 2

comptime _CHUNK_BYTES: Int = (
    CHUNK * (3 * HEAD_DIM + 2 * ITEM_COLS) * _F32_BYTES
    + (_WP_ELEMS + _KET_ELEMS + _UVD_ELEMS) * _F16_BYTES
    + HEAD_DIM * _F32_BYTES
)
"""VTCM per resident chunk: its q, k, gate, v and output rows, its three
HMX operands and `exp(G_last)`."""


@fieldwise_init
struct _Buffers(TrivialRegisterPassable):
    """VTCM buffers of one NSP; every thread computes the same addresses."""

    var q: Pointer[Float32, MutUnsafeUntrackedOrigin]
    """Block of q, `[BLOCK_TOKENS, HEAD_DIM]`."""
    var k: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var gate: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var v: Pointer[Float32, MutUnsafeUntrackedOrigin]
    """Block of v, `[BLOCK_TOKENS, ITEM_COLS]`."""
    var beta: Pointer[Float32, MutUnsafeUntrackedOrigin]
    """Block of beta logits, `[BLOCK_TOKENS, heads]`."""
    var decay_rate: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var dt_bias: Pointer[Float32, MutUnsafeUntrackedOrigin]
    """This item's head, `[HEAD_DIM]`."""
    var wp: Pointer[Float16, MutUnsafeUntrackedOrigin]
    """Per chunk, call A's left operand `[W; P | sel]`."""
    var ket: Pointer[Float16, MutUnsafeUntrackedOrigin]
    """Per chunk, call B's left operand `-KE^T`."""
    var uvd: Pointer[Float16, MutUnsafeUntrackedOrigin]
    """Per chunk, `[Uv; d]` as a right operand."""
    var glast: Pointer[Float32, MutUnsafeUntrackedOrigin]
    """Per chunk, `exp(G_last)`."""
    var scratch: Pointer[Float32, MutUnsafeUntrackedOrigin]
    """L1 scratch, `_SCRATCH` elements per HVX thread."""
    var state: Pointer[Float32, MutUnsafeUntrackedOrigin]
    """The fp32 state `[HEAD_DIM, ITEM_COLS]` in call B's result order."""
    var state_rm: Pointer[Float32, MutUnsafeUntrackedOrigin]
    """The state row-major, for the pool transfers."""
    var rhs_a: Pointer[Float16, MutUnsafeUntrackedOrigin]
    """Call A's right operand `[S; Uv; d]`."""
    var out_a: Pointer[Float16, MutUnsafeUntrackedOrigin]
    var out_b: Pointer[Float16, MutUnsafeUntrackedOrigin]
    var out_rows: Pointer[Float32, MutUnsafeUntrackedOrigin]
    """Block of outputs, `[BLOCK_TOKENS, ITEM_COLS]`."""


# ===----------------------------------------------------------------------=== #
# Vector math (HVX, fp32)
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _ld[
    w: SIMDLength
](p: Pointer[Float32, MutUnsafeUntrackedOrigin], off: Int) -> SIMD[
    DType.float32, w
]:
    return p.unsafe_load[width=w, alignment=128](off)


@inline(.always)
def _st[
    w: SIMDLength
](
    p: Pointer[Float32, MutUnsafeUntrackedOrigin],
    off: Int,
    v: SIMD[DType.float32, w],
):
    p.unsafe_store[alignment=128](off, v)


@inline(.always)
def _pair16(lo: F32x32, hi: F32x32) -> F16x64:
    """Two rows' 32 columns as one crouton vector: row-pair interleaved."""
    return lo.interleave(hi).cast[DType.float16]()


@inline(.always)
def _load_gate[
    gate_dtype: DType
](gate: Pointer[Float32, MutUnsafeUntrackedOrigin], row: Int) -> F32xD:
    """Row `row` (an element offset) of the staged raw gate in fp32. An fp16
    gate widens exactly."""
    comptime if gate_dtype == DType.float32:
        return _ld[HEAD_DIM](gate, row)
    else:
        var half = gate.unsafe_bitcast[Float16]()
        return _widen_f16(half.unsafe_load[width=64, alignment=128](row)).join(
            _widen_f16(half.unsafe_load[width=64, alignment=128](row + 64))
        )


@inline(.always)
def _widen_beta(
    beta: Pointer[Float32, MutUnsafeUntrackedOrigin],
    dst: Pointer[Float32, MutUnsafeUntrackedOrigin],
    chunk: Int,
    num_heads: Int,
):
    """Widens chunk `chunk`'s `CHUNK * num_heads` fp16 beta logits, staged
    from the block's first token, into `dst`. Whole vectors are converted, so
    `num_heads` must be a multiple of 4 and the logits past the block's end
    are never read."""
    var half = beta.unsafe_bitcast[Float16]()
    var first = chunk * CHUNK * num_heads
    for z in range(0, CHUNK * num_heads, 64):
        _st(
            dst,
            z,
            _widen_f16(half.unsafe_load[width=64, alignment=128](first + z)),
        )


@inline(.always)
def _beta_logit[
    gate_dtype: DType
](
    beta: Pointer[Float32, MutUnsafeUntrackedOrigin],
    widened: Pointer[Float32, MutUnsafeUntrackedOrigin],
    token: Int,
    chunk_token: Int,
    num_heads: Int,
    head: Int,
) -> Float32:
    """The beta logit of `token` (`chunk_token` within its chunk) and `head`
    in fp32: read from the block, or from `_widen_beta`'s copy."""
    comptime if gate_dtype == DType.float32:
        return beta.unsafe_load(token * num_heads + head)
    else:
        return widened.unsafe_load(chunk_token * num_heads + head)


# ===----------------------------------------------------------------------=== #
# L1: the state-independent part of one chunk (one HVX thread)
# ===----------------------------------------------------------------------=== #


@__llvm_metadata(`llvm.hexagon_hvx`)
def _chunk_solve(buf: _Buffers, thread_id: Int, chunk: Int):
    """Chunk `chunk`'s triangular solve and HMX operands from the scratch's
    kd, qd, uv and ab rows (`_chunk_prepare`'s state-independent half)."""
    var sc = buf.scratch.unsafe_offset(thread_id * _SCRATCH)
    var kd = sc.unsafe_offset(_OFF_KD)
    var qd = sc.unsafe_offset(_OFF_QD)
    var w_rows = sc.unsafe_offset(_OFF_W)
    var p_rows = sc.unsafe_offset(_OFF_P)
    var uv = sc.unsafe_offset(_OFF_UV)
    var d_rows = sc.unsafe_offset(_OFF_D)
    var ab = sc.unsafe_offset(_OFF_AB)

    # The triangular solve (GPU phases E and F): W = (I + A)^-1 KD and
    # Uv = (I + A)^-1 V by forward substitution, then P and d.
    for i in range(CHUNK):
        var w = _ld[HEAD_DIM](kd, i * HEAD_DIM)
        var u = _ld[ITEM_COLS](uv, i * ITEM_COLS)
        for j in range(i):
            var a = ab.unsafe_load(i * 32 + CHUNK + j)
            w = w - _ld[HEAD_DIM](w_rows, j * HEAD_DIM) * a
            u = u - _ld[ITEM_COLS](uv, j * ITEM_COLS) * a
        _st(w_rows, i * HEAD_DIM, w)
        _st(uv, i * ITEM_COLS, u)
    for i in range(CHUNK):
        var p = _ld[HEAD_DIM](qd, i * HEAD_DIM)
        var d = F32xC(0.0)
        for j in range(i + 1):
            var b = ab.unsafe_load(i * 32 + j)
            p = p - _ld[HEAD_DIM](w_rows, j * HEAD_DIM) * b
            d = d + _ld[ITEM_COLS](uv, j * ITEM_COLS) * b
        _st(p_rows, i * HEAD_DIM, p * QUERY_SCALE)
        _st(d_rows, i * ITEM_COLS, d * QUERY_SCALE)

    # [W; P | sel]: tiles 0-3 are the key blocks, rows 0-15 W and 16-31 P.
    var wp = buf.wp.unsafe_offset(chunk * _WP_ELEMS)
    comptime for kb in range(HEAD_DIM // 32):
        comptime for pr in range(CHUNK // 2):
            wp.unsafe_store[alignment=128](
                kb * TILE + pr * 64,
                _pair16(
                    _ld[32](w_rows, 2 * pr * HEAD_DIM + kb * 32),
                    _ld[32](w_rows, (2 * pr + 1) * HEAD_DIM + kb * 32),
                ),
            )
            wp.unsafe_store[alignment=128](
                kb * TILE + (CHUNK // 2 + pr) * 64,
                _pair16(
                    _ld[32](p_rows, 2 * pr * HEAD_DIM + kb * 32),
                    _ld[32](p_rows, (2 * pr + 1) * HEAD_DIM + kb * 32),
                ),
            )
    comptime SEL = (HEAD_DIM // 32) * TILE
    for z in range(TILE // 64):
        wp.unsafe_store[alignment=128](SEL + z * 64, F16x64(0.0))
    for r in range(32):
        wp.unsafe_store(
            SEL + (r // 2) * 64 + 2 * r + r % 2,
            Float16(-1.0) if r < CHUNK else Float16(1.0),
        )

    # [Uv; d] as a right operand: one tile per 32 value columns.
    var uvd = buf.uvd.unsafe_offset(chunk * _UVD_ELEMS)
    comptime for ng in range(ITEM_COLS // 32):
        comptime for pr in range(CHUNK // 2):
            uvd.unsafe_store[alignment=128](
                ng * TILE + pr * 64,
                _pair16(
                    _ld[32](uv, 2 * pr * ITEM_COLS + ng * 32),
                    _ld[32](uv, (2 * pr + 1) * ITEM_COLS + ng * 32),
                ),
            )
            uvd.unsafe_store[alignment=128](
                ng * TILE + (CHUNK // 2 + pr) * 64,
                _pair16(
                    _ld[32](d_rows, 2 * pr * ITEM_COLS + ng * 32),
                    _ld[32](d_rows, (2 * pr + 1) * ITEM_COLS + ng * 32),
                ),
            )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _chunk_prepare[
    gate_dtype: DType
](
    buf: _Buffers,
    thread_id: Int,
    chunk: Int,
    length: Int,
    head: Int,
    num_heads: Int,
):
    """Builds chunk `chunk`'s three HMX operands and glast from the block.

    Rows at and past `length` are the ragged tail: kn, qn, v and beta are 0
    there and G keeps its last value, so every operand row and column they
    touch is 0, as on the GPU.
    """
    var sc = buf.scratch.unsafe_offset(thread_id * _SCRATCH)
    var g = sc.unsafe_offset(_OFF_G)
    var kn = sc.unsafe_offset(_OFF_KN)
    var qn = sc.unsafe_offset(_OFF_QN)
    var kd = sc.unsafe_offset(_OFF_KD)
    var qd = sc.unsafe_offset(_OFF_QD)
    var ki = sc.unsafe_offset(_OFF_KI)
    var w_rows = sc.unsafe_offset(_OFF_W)
    var uv = sc.unsafe_offset(_OFF_UV)
    var ab = sc.unsafe_offset(_OFF_AB)
    var beta = sc.unsafe_offset(_OFF_BETA)
    var part = sc.unsafe_offset(_OFF_PART)
    var ke_row = sc.unsafe_offset(_OFF_KEROW)

    var t0 = chunk * CHUNK
    comptime if gate_dtype != DType.float32:
        # `w_rows` is not written before the triangular solve.
        _widen_beta(buf.beta, w_rows, chunk, num_heads)
    var decay_rate = buf.decay_rate.unsafe_load(head)
    var dt = _ld[HEAD_DIM](buf.dt_bias, 0)

    # Gate cumsum, norms, beta (GPU phases A to C).
    var g_run = F32xD(0.0)
    for i in range(CHUNK):
        var row = (t0 + i) * HEAD_DIM
        var beta_i = Float32(0.0)
        if i < length:
            var pre = _load_gate[gate_dtype](buf.gate, row) + dt
            # Sigmoids clamp their argument to [-30, 30] (an absolute error
            # under 1e-13): exp_approx_fp32 stays in range and the
            # reciprocal's argument normal.
            var gate_arg = min(max(pre * decay_rate, F32xD(-30.0)), F32xD(30.0))
            g_run = (
                g_run
                + rcp_approx_fp32(exp_approx_fp32(-gate_arg) + 1.0)
                * GATE_LOWER_BOUND
            )
            var kv = _ld[HEAD_DIM](buf.k, row)
            var qv = _ld[HEAD_DIM](buf.q, row)
            var kv_inv = rsqrt_f32((kv * kv).reduce_add() + L2NORM_EPS)
            _st(kn, i * HEAD_DIM, kv * kv_inv)
            var qv_inv = rsqrt_f32((qv * qv).reduce_add() + L2NORM_EPS)
            _st(qn, i * HEAD_DIM, qv * qv_inv)
            _st(uv, i * ITEM_COLS, _ld[ITEM_COLS](buf.v, (t0 + i) * ITEM_COLS))
            var beta_arg = min(
                max(
                    _beta_logit[gate_dtype](
                        buf.beta, w_rows, t0 + i, i, num_heads, head
                    ),
                    Float32(-30.0),
                ),
                Float32(30.0),
            )
            beta_i = rcp_approx_fp32(exp_approx_fp32(-beta_arg) + 1.0)
        else:
            _st(kn, i * HEAD_DIM, F32xD(0.0))
            _st(qn, i * HEAD_DIM, F32xD(0.0))
            _st(uv, i * ITEM_COLS, F32xC(0.0))
        _st(g, i * HEAD_DIM, g_run)
        beta.unsafe_store(i, beta_i)
        beta.unsafe_store(CHUNK + i, beta_i)

    var g_last = g_run
    _st(buf.glast, chunk * HEAD_DIM, exp_approx_fp32(g_last))

    # Decay apply; -KE^T is scattered as fp16 pairs of key rows (one 32-bit
    # word per key pair and token) into its crouton.
    var ket = buf.ket.unsafe_offset(chunk * _KET_ELEMS)
    var ket_words = ket.unsafe_bitcast[UInt32]()
    for z in range(_KET_ELEMS // 64):
        ket.unsafe_store[alignment=128](z * 64, F16x64(0.0))
    var ke_words = ke_row.unsafe_bitcast[UInt32]()
    for i in range(CHUNK):
        var gi = _ld[HEAD_DIM](g, i * HEAD_DIM)
        var e = exp_approx_fp32(gi)
        var kni = _ld[HEAD_DIM](kn, i * HEAD_DIM)
        _st(kd, i * HEAD_DIM, kni * e)
        _st(qd, i * HEAD_DIM, _ld[HEAD_DIM](qn, i * HEAD_DIM) * e)
        _st(ki, i * HEAD_DIM, kni * exp_approx_fp32(-gi))
        var ke = kni * exp_approx_fp32(g_last - gi) * (-beta.unsafe_load(i))
        ke_row.unsafe_bitcast[Float16]().unsafe_store[alignment=128](
            0, ke.cast[DType.float16]()
        )
        for pr in range(HEAD_DIM // 2):
            ket_words.unsafe_store(
                (pr // 16) * 512 + (pr % 16) * 32 + i, ke_words.unsafe_load(pr)
            )

    # A and B (GPU phase D), one row i per pass: lanes 0-15 hold B[i, :],
    # lanes 16-31 A[i, :]. The 32 dot products reduce together: each pass
    # halves the vector count and keeps lane order.
    var lane = iota[DType.int32, 32]()
    var col = lane & 15
    var beta_pair = _ld[32](beta, 0)
    for i in range(CHUNK):
        var qdi = _ld[HEAD_DIM](qd, i * HEAD_DIM)
        var kdi = _ld[HEAD_DIM](kd, i * HEAD_DIM)
        comptime for j in range(CHUNK):
            var kij = _ld[HEAD_DIM](ki, j * HEAD_DIM)
            _st(part, j * 32, (qdi * kij).reduce_add[32]())
            _st(part, (CHUNK + j) * 32, (kdi * kij).reduce_add[32]())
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
        _st(
            ab,
            i * 32,
            keep.select(_ld[32](part, 0) * beta_pair, F32x32(0.0)),
        )

    _chunk_solve(buf, thread_id, chunk)


# ===----------------------------------------------------------------------=== #
# The chunk walk's HVX steps (thread t owns key rows 32t .. 32t + 31)
# ===----------------------------------------------------------------------=== #


@__llvm_metadata(`llvm.hexagon_hvx`)
def _walk_step(
    buf: _Buffers,
    thread_id: Int,
    finish: Bool,
    prepare: Bool,
    prev_chunk: Int,
    prev_length: Int,
    next_chunk: Int,
):
    """Closes the previous chunk and opens the next one.

    `finish`: `S <- glast S + KE^T Ucorr` from call B's result, and the
    previous chunk's output rows from call A's (threads 2 and 3).
    `prepare`: the fp16 copy of S and the next chunk's `[Uv; d]` into call
    A's right operand (threads 0 and 1 copy).
    """
    var kb = thread_id
    var gl = buf.glast.unsafe_offset(prev_chunk * HEAD_DIM)
    comptime for nb in range(ITEM_COLS // 32):
        comptime for pr in range(16):
            var off = (kb * (ITEM_COLS // 32) + nb) * TILE + pr * 64
            var s = _ld[64](buf.state, off)
            if finish:
                var k0 = kb * 32 + 2 * pr
                var decay = F32x32(gl.unsafe_load(k0)).interleave(
                    F32x32(gl.unsafe_load(k0 + 1))
                )
                s = (
                    s * decay
                    + buf.out_b.unsafe_load[width=64, alignment=128](off).cast[
                        DType.float32
                    ]()
                )
                _st(buf.state, off, s)
            if prepare:
                buf.rhs_a.unsafe_store[alignment=128](
                    (nb * (KA // 32) + kb) * TILE + pr * 64,
                    s.cast[DType.float16](),
                )
    if prepare and thread_id < ITEM_COLS // 32:
        var src = buf.uvd.unsafe_offset(
            next_chunk * _UVD_ELEMS + thread_id * TILE
        )
        var dst = buf.rhs_a.unsafe_offset(
            (thread_id * (KA // 32) + HEAD_DIM // 32) * TILE
        )
        comptime for z in range(TILE // 64):
            dst.unsafe_store[alignment=128](
                z * 64, src.unsafe_load[width=64, alignment=128](z * 64)
            )
    if finish and thread_id >= 2 and thread_id < 2 + ITEM_COLS // 32:
        var nb = thread_id - 2
        comptime for pr in range(CHUNK // 2):
            var r = 2 * pr
            if r < prev_length:
                var rows = (
                    buf.out_a.unsafe_load[width=64, alignment=128](
                        nb * TILE + (CHUNK // 2 + pr) * 64
                    )
                    .cast[DType.float32]()
                    .deinterleave()
                )
                var dst = (prev_chunk * CHUNK + r) * ITEM_COLS + nb * 32
                _st(buf.out_rows, dst, rows[0])
                if r + 1 < prev_length:
                    _st(buf.out_rows, dst + ITEM_COLS, rows[1])


@__llvm_metadata(`llvm.hexagon_hvx`)
def _state_layout(buf: _Buffers, thread_id: Int, to_walk_order: Bool):
    """Moves this thread's 32 key rows between row-major and walk order."""
    var kb = thread_id
    comptime for nb in range(ITEM_COLS // 32):
        comptime for pr in range(16):
            var off = (kb * (ITEM_COLS // 32) + nb) * TILE + pr * 64
            var rm = (kb * 32 + 2 * pr) * ITEM_COLS + nb * 32
            if to_walk_order:
                _st(
                    buf.state,
                    off,
                    _ld[32](buf.state_rm, rm).interleave(
                        _ld[32](buf.state_rm, rm + ITEM_COLS)
                    ),
                )
            else:
                var rows = _ld[64](buf.state, off).deinterleave()
                _st(buf.state_rm, rm, rows[0])
                _st(buf.state_rm, rm + ITEM_COLS, rows[1])


# ===----------------------------------------------------------------------=== #
# The kernel
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _alloc[
    T: AnyType, alignment: Int = 128
](mut vtcm: VTCMAllocator, count: Int) -> Pointer[T, MutUnsafeUntrackedOrigin]:
    return vtcm.alloc[T, alignment](count).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()


@inline(.always)
def _bytes[
    T: AnyType, origin: MutOrigin
](p: Pointer[T, origin]) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
    return p.unsafe_bitcast[UInt8]().as_unsafe_any_origin()


@inline(.never)
def kda_chunk_body[
    num_cores: Int, gate_dtype: DType = DType.float32
](
    q: Pointer[Float32, MutUnsafeAnyOrigin],
    k: Pointer[Float32, MutUnsafeAnyOrigin],
    v: Pointer[Float32, MutUnsafeAnyOrigin],
    raw_gate: Pointer[Scalar[gate_dtype], MutUnsafeAnyOrigin],
    beta_logits: Pointer[Scalar[gate_dtype], MutUnsafeAnyOrigin],
    decay_rate: Pointer[Float32, MutUnsafeAnyOrigin],
    dt_bias: Pointer[Float32, MutUnsafeAnyOrigin],
    cu_seqlens: Pointer[Int32, MutUnsafeAnyOrigin],
    pool: Pointer[Float32, MutUnsafeAnyOrigin],
    state_indices: Pointer[Int32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
    num_heads: Int,
    batch: Int,
    qkv_row_stride: Int = 0,
):
    """One NSP's work items over every sequence; see the module docstring.

    A device body: it runs on the threads of the launch it is called from
    (`THREAD_MASK`, which its barriers count), so a layer kernel can call it as
    a stage. The token count is not an argument; each sequence's length is
    read from `cu_seqlens` on the device. Cores come from `num_cores`, the
    threads and the VTCM budget from the target, and the stage allocates its
    VTCM from the base, so a caller must not hold VTCM across it.

    The body is scalar: vector work lives in `hexagon_hvx` helpers that only
    HVX threads call, so none of it can land on the HMX/DMA thread, and every
    barrier is a call site all threads pass.

    `raw_gate` and `beta_logits` are fp32 or, as `f_b_proj` and `b_proj`
    produce them, fp16 (`gate_dtype`); an fp16 gate is staged as it is and
    widened exactly where it is read, so the prefill layer needs no cast ops.
    The fp16 form needs `num_heads` to be a multiple of 4.

    `qkv_row_stride` is the element distance between two tokens' rows of `q`,
    `k` and `v` when they are views of one `[tokens, 3 * heads * 128]` buffer
    (the fused conv's output, `k` and `v` offset by `heads * 128` and
    `2 * heads * 128`); 0 means contiguous `[tokens, heads, 128]` rows.
    """
    comptime assert (
        HVX_WORKERS >= WALK_THREADS
    ), "the walk gives each of its HVX threads one 32-row key block"
    var core = Int(npu_core_idx())
    var tid = UInt32(npu_thread_idx())
    var is_hvx = Int(tid) < HVX_WORKERS
    var is_walker = Int(tid) < WALK_THREADS
    var is_hmx = tid == HMX_THREAD

    var num_items = num_heads * (HEAD_DIM // ITEM_COLS)
    # A layer kernel launches more threads than `THREAD_MASK`; the others
    # skip the body.
    if core >= num_items or (THREAD_MASK >> Int(tid)) & 1 == 0:
        return

    var vtcm = VTCMAllocator()
    # The HMX bias init writes at the VTCM base.
    _ = vtcm.alloc[UInt8, HMX_ALIGNMENT](HMX_ALIGNMENT)
    var buf = _Buffers(
        q=_alloc[Float32](vtcm, BLOCK_TOKENS * HEAD_DIM),
        k=_alloc[Float32](vtcm, BLOCK_TOKENS * HEAD_DIM),
        gate=_alloc[Float32](vtcm, BLOCK_TOKENS * HEAD_DIM),
        v=_alloc[Float32](vtcm, BLOCK_TOKENS * ITEM_COLS),
        beta=_alloc[Float32](vtcm, BLOCK_TOKENS * num_heads),
        decay_rate=_alloc[Float32](vtcm, num_heads),
        dt_bias=_alloc[Float32](vtcm, HEAD_DIM),
        wp=_alloc[Float16, HMX_ALIGNMENT](vtcm, BLOCK_CHUNKS * _WP_ELEMS),
        ket=_alloc[Float16, HMX_ALIGNMENT](vtcm, BLOCK_CHUNKS * _KET_ELEMS),
        uvd=_alloc[Float16, HMX_ALIGNMENT](vtcm, BLOCK_CHUNKS * _UVD_ELEMS),
        glast=_alloc[Float32](vtcm, BLOCK_CHUNKS * HEAD_DIM),
        scratch=_alloc[Float32](vtcm, HVX_WORKERS * _SCRATCH),
        state=_alloc[Float32](vtcm, HEAD_DIM * ITEM_COLS),
        state_rm=_alloc[Float32](vtcm, HEAD_DIM * ITEM_COLS),
        rhs_a=_alloc[Float16, HMX_ALIGNMENT](vtcm, KA * ITEM_COLS),
        out_a=_alloc[Float16, HMX_ALIGNMENT](vtcm, 32 * ITEM_COLS),
        out_b=_alloc[Float16, HMX_ALIGNMENT](vtcm, HEAD_DIM * ITEM_COLS),
        out_rows=_alloc[Float32](vtcm, BLOCK_TOKENS * ITEM_COLS),
    )

    comptime gate_bytes = size_of[Scalar[gate_dtype]]()
    var token_stride = num_heads * HEAD_DIM
    var token_bytes = token_stride * _F32_BYTES
    var gate_token_bytes = token_stride * gate_bytes
    var qkv_stride = qkv_row_stride if qkv_row_stride > 0 else token_stride
    var qkv_token_bytes = qkv_stride * _F32_BYTES
    if is_hmx:
        _ = hmx_matmul_bias_init_16b()
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                tid,
                _bytes(decay_rate),
                num_heads * _F32_BYTES,
                _bytes(buf.decay_rate),
                0,
            )
        )

    for item in range(core, num_items, num_cores):
        var head = item // (HEAD_DIM // ITEM_COLS)
        var col0 = (item % (HEAD_DIM // ITEM_COLS)) * ITEM_COLS
        if is_hmx:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    tid,
                    _bytes(dt_bias.unsafe_offset(head * HEAD_DIM)),
                    _ROW_BYTES,
                    _bytes(buf.dt_bias),
                    0,
                )
            )

        for b in range(batch):
            var start = Int(cu_seqlens.unsafe_load(b))
            var end = Int(cu_seqlens.unsafe_load(b + 1))
            if end <= start:
                continue
            var slot = Int(state_indices.unsafe_load(b))
            # K_FIRST: key row `r` of this head's state is HEAD_DIM wide.
            var state_ddr = pool.unsafe_offset(
                (slot * num_heads + head) * HEAD_DIM * HEAD_DIM + col0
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

            var t0 = start
            while t0 < end:
                var n = min(BLOCK_TOKENS, end - t0)
                var num_chunks = (n + CHUNK - 1) // CHUNK
                var head_off = t0 * token_stride + head * HEAD_DIM
                var qkv_off = t0 * qkv_stride + head * HEAD_DIM
                if is_hmx:
                    _ = DMAOps.wait(
                        DMAOps.submit_2d(
                            tid,
                            _bytes(q.unsafe_offset(qkv_off)),
                            _bytes(buf.q),
                            UInt32(n),
                            UInt32(_ROW_BYTES),
                            UInt32(_ROW_BYTES),
                            UInt32(qkv_token_bytes),
                            0,
                        )
                    )
                    _ = DMAOps.wait(
                        DMAOps.submit_2d(
                            tid,
                            _bytes(k.unsafe_offset(qkv_off)),
                            _bytes(buf.k),
                            UInt32(n),
                            UInt32(_ROW_BYTES),
                            UInt32(_ROW_BYTES),
                            UInt32(qkv_token_bytes),
                            0,
                        )
                    )
                    _ = DMAOps.wait(
                        DMAOps.submit_2d(
                            tid,
                            raw_gate.unsafe_offset(head_off).unsafe_bitcast[
                                UInt8
                            ](),
                            _bytes(buf.gate),
                            UInt32(n),
                            UInt32(HEAD_DIM * gate_bytes),
                            UInt32(HEAD_DIM * gate_bytes),
                            UInt32(gate_token_bytes),
                            0,
                        )
                    )
                    _ = DMAOps.wait(
                        DMAOps.submit_2d(
                            tid,
                            v.unsafe_offset(qkv_off + col0).unsafe_bitcast[
                                UInt8
                            ](),
                            _bytes(buf.v),
                            UInt32(n),
                            UInt32(_ITEM_BYTES),
                            UInt32(_ITEM_BYTES),
                            UInt32(qkv_token_bytes),
                            0,
                        )
                    )
                    _ = DMAOps.wait(
                        DMAOps.submit_linear_copy(
                            tid,
                            _bytes(beta_logits.unsafe_offset(t0 * num_heads)),
                            n * num_heads * gate_bytes,
                            _bytes(buf.beta),
                            0,
                        )
                    )
                sync_threads[THREAD_MASK](tid)

                if is_hvx:
                    for c in range(Int(tid), num_chunks, HVX_WORKERS):
                        _chunk_prepare[gate_dtype](
                            buf,
                            Int(tid),
                            c,
                            min(CHUNK, n - c * CHUNK),
                            head,
                            num_heads,
                        )
                sync_threads[THREAD_MASK](tid)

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
                    sync_threads[THREAD_MASK](tid)
                    if is_hmx:
                        hmx_mm(
                            _bytes(buf.out_a),
                            _bytes(buf.wp.unsafe_offset(c * _WP_ELEMS)),
                            _bytes(buf.rhs_a),
                            32,
                            KA,
                            ITEM_COLS,
                        )
                        hmx_mm(
                            _bytes(buf.out_b),
                            _bytes(buf.ket.unsafe_offset(c * _KET_ELEMS)),
                            _bytes(buf.out_a),
                            HEAD_DIM,
                            32,
                            ITEM_COLS,
                        )
                    sync_threads[THREAD_MASK](tid)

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
                sync_threads[THREAD_MASK](tid)
                if is_hmx:
                    _ = DMAOps.wait(
                        DMAOps.submit_2d(
                            tid,
                            _bytes(buf.out_rows),
                            output.unsafe_offset(
                                head_off + col0
                            ).unsafe_bitcast[UInt8](),
                            UInt32(n),
                            UInt32(_ITEM_BYTES),
                            UInt32(token_bytes),
                            UInt32(_ITEM_BYTES),
                            0,
                        )
                    )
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


def kda_chunk_kernel[
    num_cores: Int, gate_dtype: DType = DType.float32
](
    q: Pointer[Float32, MutUnsafeAnyOrigin],
    k: Pointer[Float32, MutUnsafeAnyOrigin],
    v: Pointer[Float32, MutUnsafeAnyOrigin],
    raw_gate: Pointer[Scalar[gate_dtype], MutUnsafeAnyOrigin],
    beta_logits: Pointer[Scalar[gate_dtype], MutUnsafeAnyOrigin],
    decay_rate: Pointer[Float32, MutUnsafeAnyOrigin],
    dt_bias: Pointer[Float32, MutUnsafeAnyOrigin],
    cu_seqlens: Pointer[Int32, MutUnsafeAnyOrigin],
    pool: Pointer[Float32, MutUnsafeAnyOrigin],
    state_indices: Pointer[Int32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
    num_heads: Int,
    batch: Int,
):
    """Launches `kda_chunk_body`."""
    kda_chunk_body[num_cores, gate_dtype](
        q,
        k,
        v,
        raw_gate,
        beta_logits,
        decay_rate,
        dt_bias,
        cu_seqlens,
        pool,
        state_indices,
        output,
        num_heads,
        batch,
    )


def kda_chunk[
    num_cores: Int = DRAGONFLY_NUM_CORES, gate_dtype: DType = DType.float32
](
    q: Pointer[Float32, MutUnsafeAnyOrigin],
    k: Pointer[Float32, MutUnsafeAnyOrigin],
    v: Pointer[Float32, MutUnsafeAnyOrigin],
    raw_gate: Pointer[Scalar[gate_dtype], MutUnsafeAnyOrigin],
    beta_logits: Pointer[Scalar[gate_dtype], MutUnsafeAnyOrigin],
    decay_rate: Pointer[Float32, MutUnsafeAnyOrigin],
    dt_bias: Pointer[Float32, MutUnsafeAnyOrigin],
    cu_seqlens: Pointer[Int32, MutUnsafeAnyOrigin],
    pool: Pointer[Float32, MutUnsafeAnyOrigin],
    state_indices: Pointer[Int32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
    num_heads: Int,
    head_dim: Int,
    batch: Int,
    ctx: DeviceContext,
) raises:
    """Launches `kda_chunk_kernel` over `num_cores` NSPs."""
    if head_dim != HEAD_DIM:
        raise Error(
            "attention.glm53.kda.chunk: head_dim must be ",
            HEAD_DIM,
            ", got ",
            head_dim,
        )
    comptime if gate_dtype != DType.float32:
        if num_heads % 4 != 0:
            raise Error(
                (
                    "attention.glm53.kda.chunk: fp16 gates need a multiple of 4"
                    " heads, got "
                ),
                num_heads,
            )
    comptime func = kda_chunk_kernel[num_cores, gate_dtype]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=num_cores, core_thread_mask=UInt32(THREAD_MASK)
        ),
        compiled,
        q,
        k,
        v,
        raw_gate,
        beta_logits,
        decay_rate,
        dt_bias,
        cu_seqlens,
        pool,
        state_indices,
        output,
        num_heads,
        batch,
    )


@extensibility.register("attention.glm53.kda.chunk", DRAGONFLY)
struct Glm53KdaChunk:
    """KDA's recurrence over a ragged batch, chunked, mutating the state pool.

    Same operands as `attention.glm53.kda.recurrence`, so a pipeline can pick either
    by token count: `output [total_tokens, heads, 128]`, `q`, `k`, `v`,
    `raw_gate` `[total_tokens, heads, 128]`, `beta_logits [total_tokens,
    heads]`, `decay_rate [heads]`, `dt_bias [heads, 128]`, `cu_seqlens [batch +
    1]`, `state_pool [num_rows, heads, 128, 128]` K_FIRST (mutated at the
    named rows), `state_indices [batch]`.
    """

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        k: Some[Input & Tensor],
        v: Some[Input & Tensor],
        raw_gate: Some[Input & Tensor],
        beta_logits: Some[Input & Tensor],
        decay_rate: Some[Input & Tensor],
        dt_bias: Some[Input & Tensor],
        cu_seqlens: Some[Input & Tensor],
        state_pool: Some[MutableInput & Tensor],
        state_indices: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(v), TileTensorable)
        comptime assert conforms_to(type_of(raw_gate), TileTensorable)
        comptime assert conforms_to(type_of(beta_logits), TileTensorable)
        comptime assert conforms_to(type_of(decay_rate), TileTensorable)
        comptime assert conforms_to(type_of(dt_bias), TileTensorable)
        comptime assert conforms_to(type_of(cu_seqlens), TileTensorable)
        comptime assert conforms_to(type_of(state_pool), TileTensorable)
        comptime assert conforms_to(type_of(state_indices), TileTensorable)
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert type_of(output).dtype == .float32
        comptime assert type_of(q).dtype == .float32
        comptime assert type_of(k).dtype == .float32
        comptime assert type_of(v).dtype == .float32
        comptime assert type_of(raw_gate).dtype == .float32
        comptime assert type_of(beta_logits).dtype == .float32
        comptime assert type_of(decay_rate).dtype == .float32
        comptime assert type_of(dt_bias).dtype == .float32
        comptime assert type_of(cu_seqlens).dtype == .int32
        comptime assert type_of(state_pool).dtype == .float32
        comptime assert type_of(state_indices).dtype == .int32
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(k).rank == 3
        comptime assert type_of(v).rank == 3
        comptime assert type_of(raw_gate).rank == 3
        comptime assert type_of(beta_logits).rank == 2
        comptime assert type_of(decay_rate).rank == 1
        comptime assert type_of(dt_bias).rank == 2
        comptime assert type_of(cu_seqlens).rank == 1
        comptime assert type_of(state_pool).rank == 4
        comptime assert type_of(state_indices).rank == 1
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "attention.glm53.kda.chunk: unsupported target ",
                ctx.target.device_kind_label(),
            )
        var total_tokens = Int(q.shape()[0].value())
        var num_heads = Int(q.shape()[1].value())
        var head_dim = Int(q.shape()[2].value())
        var batch = Int(state_indices.shape()[0].value())
        comptime for i in range(3):
            if (
                Int(k.shape()[i].value()) != Int(q.shape()[i].value())
                or Int(v.shape()[i].value()) != Int(q.shape()[i].value())
                or Int(raw_gate.shape()[i].value()) != Int(q.shape()[i].value())
                or Int(output.shape()[i].value()) != Int(q.shape()[i].value())
            ):
                raise Error(
                    "attention.glm53.kda.chunk: q, k, v, raw_gate and output"
                    " must share [total_tokens, heads, head_dim]"
                )
        if (
            Int(beta_logits.shape()[0].value()) != total_tokens
            or Int(beta_logits.shape()[1].value()) != num_heads
        ):
            raise Error(
                "attention.glm53.kda.chunk: beta_logits must be [tokens, heads]"
            )
        if Int(decay_rate.shape()[0].value()) != num_heads:
            raise Error("attention.glm53.kda.chunk: decay_rate must be [heads]")
        if (
            Int(dt_bias.shape()[0].value()) != num_heads
            or Int(dt_bias.shape()[1].value()) != head_dim
        ):
            raise Error(
                "attention.glm53.kda.chunk: dt_bias must be [heads, head_dim]"
            )
        if (
            Int(state_pool.shape()[1].value()) != num_heads
            or Int(state_pool.shape()[2].value()) != head_dim
            or Int(state_pool.shape()[3].value()) != head_dim
        ):
            raise Error(
                "attention.glm53.kda.chunk: state_pool must be"
                " [rows, heads, head_dim, head_dim]"
            )
        if Int(cu_seqlens.shape()[0].value()) != batch + 1:
            raise Error(
                "attention.glm53.kda.chunk: cu_seqlens must be [batch + 1]"
            )
        var q_ptr = (
            q.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var k_ptr = (
            k.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var v_ptr = (
            v.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var raw_gate_ptr = (
            raw_gate.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var beta_logits_ptr = (
            beta_logits.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var decay_rate_ptr = (
            decay_rate.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var dt_bias_ptr = (
            dt_bias.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var cu_seqlens_ptr = (
            cu_seqlens.to_tile_tensor[.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var state_pool_ptr = (
            state_pool.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var state_indices_ptr = (
            state_indices.to_tile_tensor[.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var output_ptr = (
            output.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        kda_chunk(
            q_ptr,
            k_ptr,
            v_ptr,
            raw_gate_ptr,
            beta_logits_ptr,
            decay_rate_ptr,
            dt_bias_ptr,
            cu_seqlens_ptr,
            state_pool_ptr,
            state_indices_ptr,
            output_ptr,
            num_heads,
            head_dim,
            batch,
            ctx,
        )
