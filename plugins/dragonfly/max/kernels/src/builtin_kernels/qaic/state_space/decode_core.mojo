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
"""`gated_delta_decode_core`: one Gated DeltaNet decode step in one launch.

Fuses conv, silu, gates, recurrence and gated norm (the ops of `gdn.py`) in fp32
with one output rounding. `-D DRAGONFLY_LAYER_STAMP=True` stamps each stage (`ST_GDN_*`).
"""

from std.math import ceildiv

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.qshim import hexagon_dm_wait
from qaic_max.sync import (
    sync_hvx_threads,
    sync_threads,
)
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from ..glm53.common import split_range
from ..glm53.kda_conv import _submit_bytes, _submit_rows
from ..glm53.kda_decode_core import _gated_rms_norm
from ..glm53.mhc import _widen_f16
from ..softmax.exp import exp_approx_fp32, rcp_approx_fp32
from ..utils import DRAGONFLY_NUM_CORES, DRAGONFLY_VTCM_BYTES, global_barrier
from ..glm53.layer_trace import (
    GLM53_TRACE_BYTES,
    DRAGONFLY_LAYER_STAMP,
    DRAGONFLY_STAMP_VTCM_RESERVE,
    glm53_stamp,
    glm53_stamp_close,
    glm53_stamp_open,
)
from .conv1d import _conv1d_seq_edges
from .deferred_state import NoRegionMap, StateMap, state_at
from .hvx import COMPUTE_THREADS, DMA_THREAD, F32_LANES, splat_f32
from .recurrence import _SCALARS, _recurrence_prep, _recurrence_tile

# Per-stage stamp ids of `gated_delta_decode_core_kernel` (8 bits,
# measurement build only; see `glm53/layer_trace.mojo`).
comptime ST_GDN_LOAD: Int = 0
comptime ST_GDN_BAR: Int = 1
comptime ST_GDN_CONV: Int = 2
comptime ST_GDN_PREP: Int = 3
comptime ST_GDN_RECUR: Int = 4
comptime ST_GDN_STORE: Int = 5

comptime DECODE_CORE_KERNEL_SIZE: Int = 4
"""The conv width the fused step supports, Qwen's."""

comptime _WINDOW: Int = DECODE_CORE_KERNEL_SIZE - 1
comptime _L: Int = F32_LANES
comptime _PIECE: Int = 64
"""Channels one compute thread convolves at a time: one fp16 vector."""

comptime _F16_BYTES: Int = 2
comptime _F32_BYTES: Int = 4
comptime _ALIGN: Int = 128
comptime _VTCM_SLACK: Int = 32 * _ALIGN

comptime SOFTPLUS_LINEAR_ABOVE: Float32 = 10.0
"""`gdn.py`'s `_SOFTPLUS_LINEAR_ABOVE`: softplus(x) is x above it."""

comptime _F32x = SIMD[DType.float32, _L]


@always_inline
def _sigmoid(x: _F32x) -> _F32x:
    """As `attention.glm53.kda.decode_core`'s: the argument clamped to
    [-30, 30] keeps `exp_approx_fp32` in range and the reciprocal's argument
    normal."""
    return rcp_approx_fp32(exp_approx_fp32(-x.clamp(-30.0, 30.0)) + 1.0)


@always_inline
def _window_floats(width: Int) -> Int:
    """A `[width, 3]` window block plus the fp32 vector the conv's window
    gather over-reads past its last channel."""
    return width * _WINDOW + _L


@always_inline
def _round(n_bytes: Int) -> Int:
    return ceildiv(n_bytes, _ALIGN) * _ALIGN


def decode_core_vtcm_bytes[KD: Int, VD: Int](units: Int, pairs: Int) -> Int:
    """Returns the VTCM one core needs for `units` (sequence, value head)
    units reading `pairs` (sequence, key head) pairs."""
    var qk = 2 * KD
    var pair_bytes = (
        _round(pairs * qk * _F16_BYTES)
        + _round(pairs * qk * _F32_BYTES)
        + _round(pairs * qk * DECODE_CORE_KERNEL_SIZE * _F16_BYTES)
        + _round(pairs * qk * DECODE_CORE_KERNEL_SIZE * _F32_BYTES)
        + _round(pairs * _window_floats(qk) * _F32_BYTES)
        + _round(pairs * qk * _F32_BYTES)
    )
    var unit_bytes = (
        _round(units * VD * _F16_BYTES)
        + _round(units * VD * _F32_BYTES)
        + _round(units * VD * DECODE_CORE_KERNEL_SIZE * _F16_BYTES)
        + _round(units * VD * DECODE_CORE_KERNEL_SIZE * _F32_BYTES)
        + _round(units * _window_floats(VD) * _F32_BYTES)
        + _round(units * VD * _F32_BYTES)
        + _round(units * VD * _F16_BYTES)
        + _round(units * 2 * _L * _F32_BYTES)
        + 2 * _round(units * KD * _L * _F32_BYTES)
        + _round(units * _SCALARS * _L * _F32_BYTES)
        + _round(units * KD * VD * _F32_BYTES)
        + _round(units * VD * _F32_BYTES)
        + _round(units * VD * _F16_BYTES)
    )
    return (
        pair_bytes
        + unit_bytes
        + _round(VD * _F16_BYTES)
        + _round(VD * _F32_BYTES)
        + _VTCM_SLACK
    )


@fieldwise_init
struct _Plan(TrivialRegisterPassable):
    """One core's units and its VTCM, in the order `_plan` allocates it.

    VTCM is the kernel's own for the launch, so its pointers are untracked.

    Units `[u0, u1)` are `seq * nv + value_head`; pairs `[p0, p1)` are the
    `seq * nk + key_head` they read. Per pair, `qk*` hold the key head's
    query channels then its key channels.
    """

    var nv: Int
    var nk: Int
    var group: Int
    var key_dim: Int
    var value_dim: Int
    var conv_dim: Int
    var conv_stride: Int
    var u0: Int
    var u1: Int
    var p0: Int
    var p1: Int
    var qk16: Pointer[Float16, MutUnsafeUntrackedOrigin]
    var qk32: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var qkw16: Pointer[Float16, MutUnsafeUntrackedOrigin]
    var qkw32: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var qkwin: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var qkout: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var v16: Pointer[Float16, MutUnsafeUntrackedOrigin]
    var v32: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var vw16: Pointer[Float16, MutUnsafeUntrackedOrigin]
    var vw32: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var vwin: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var vout: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var z16: Pointer[Float16, MutUnsafeUntrackedOrigin]
    var gates: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var q_splat: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var k_splat: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var scalars: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var state: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var rec: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var normed: Pointer[Float16, MutUnsafeUntrackedOrigin]
    var normw16: Pointer[Float16, MutUnsafeUntrackedOrigin]
    var normw32: Pointer[Float32, MutUnsafeUntrackedOrigin]

    @always_inline
    def units(self) -> Int:
        return self.u1 - self.u0

    @always_inline
    def pairs(self) -> Int:
        return self.p1 - self.p0

    @always_inline
    def pair_of(self, u: Int) -> Int:
        """The (sequence, key head) pair unit `u` reads."""
        return (u // self.nv) * self.nk + (u % self.nv) // self.group


@always_inline
def _plan[
    KD: Int, VD: Int, num_cores: Int
](batch: Int, nv: Int, nk: Int, conv_stride: Int = 0) -> _Plan:
    var group = nv // nk
    var key_dim = nk * KD
    var value_dim = nv * VD
    var units = split_range(Int(npu_core_idx()), batch * nv, num_cores)
    var u0 = units[0]
    var u1 = units[1]
    var p0 = 0
    var p1 = 0
    if u1 > u0:
        p0 = (u0 // nv) * nk + (u0 % nv) // group
        p1 = ((u1 - 1) // nv) * nk + ((u1 - 1) % nv) // group + 1
    var n_units = max(u1 - u0, 1)
    var n_pairs = max(p1 - p0, 1)
    comptime qk = 2 * KD
    comptime K = DECODE_CORE_KERNEL_SIZE
    var vtcm = VTCMAllocator()
    var qk16 = vtcm.alloc[Float16](n_pairs * qk).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var qk32 = vtcm.alloc[Float32](n_pairs * qk).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var qkw16 = vtcm.alloc[Float16](n_pairs * qk * K).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var qkw32 = vtcm.alloc[Float32](n_pairs * qk * K).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var qkwin = vtcm.alloc[Float32](
        n_pairs * _window_floats(qk)
    ).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var qkout = vtcm.alloc[Float32](n_pairs * qk).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var v16 = vtcm.alloc[Float16](n_units * VD).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var v32 = vtcm.alloc[Float32](n_units * VD).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var vw16 = vtcm.alloc[Float16](n_units * VD * K).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var vw32 = vtcm.alloc[Float32](n_units * VD * K).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var vwin = vtcm.alloc[Float32](
        n_units * _window_floats(VD)
    ).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var vout = vtcm.alloc[Float32](n_units * VD).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var z16 = vtcm.alloc[Float16](n_units * VD).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var gates = vtcm.alloc[Float32](n_units * 2 * _L).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var q_splat = vtcm.alloc[Float32](n_units * KD * _L).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var k_splat = vtcm.alloc[Float32](n_units * KD * _L).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var scalars = vtcm.alloc[Float32](
        n_units * _SCALARS * _L
    ).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var state = vtcm.alloc[Float32](n_units * KD * VD).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var rec = vtcm.alloc[Float32](n_units * VD).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var normed = vtcm.alloc[Float16](n_units * VD).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var normw16 = vtcm.alloc[Float16](VD).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var normw32 = vtcm.alloc[Float32](VD).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    return _Plan(
        nv,
        nk,
        group,
        key_dim,
        value_dim,
        2 * key_dim + value_dim,
        conv_stride if conv_stride > 0 else 2 * key_dim + value_dim,
        u0,
        u1,
        p0,
        p1,
        qk16,
        qk32,
        qkw16,
        qkw32,
        qkwin,
        qkout,
        v16,
        v32,
        vw16,
        vw32,
        vwin,
        vout,
        z16,
        gates,
        q_splat,
        k_splat,
        scalars,
        state,
        rec,
        normed,
        normw16,
        normw32,
    )


@always_inline
def _any[
    T: AnyType
](p: Pointer[T, MutUnsafeUntrackedOrigin]) -> Pointer[T, MutUnsafeAnyOrigin]:
    """A `_Plan` pointer as the shared kernel bodies take it."""
    return p.unsafe_origin_cast[MutUnsafeAnyOrigin]()


@always_inline
def _bytes[
    dtype: DType
](p: Pointer[Scalar[dtype], MutUnsafeAnyOrigin]) -> Pointer[
    UInt8, MutUnsafeAnyOrigin
]:
    return p.unsafe_bitcast[UInt8]()


@inline(.never)
def _stage_load[
    KD: Int, VD: Int
](
    plan: _Plan,
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    z: Pointer[Float16, MutUnsafeAnyOrigin],
    conv_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    norm_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    conv_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    conv_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    recurrent_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    recurrent_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    """Stage 0: the DMA thread stages the inputs, weights and windows; each
    compute thread submits its units' state loads, left in flight."""
    comptime K = DECODE_CORE_KERNEL_SIZE
    comptime qk = 2 * KD
    var tid = UInt32(npu_thread_idx())
    var conv_dim = plan.conv_dim
    var conv_stride = plan.conv_stride
    if plan.units() > 0:
        if tid == DMA_THREAD:
            _submit_bytes(
                tid,
                _bytes(norm_weight),
                VD * _F16_BYTES,
                _bytes(_any(plan.normw16)),
            )
            for p in range(plan.p0, plan.p1):
                var s = p // plan.nk
                var kh = p % plan.nk
                var lp = p - plan.p0
                var row = Int(row_offsets.unsafe_load(s))
                var slot = Int(conv_rows.unsafe_load(s))
                for part in range(2):
                    var c = part * plan.key_dim + kh * KD
                    _submit_bytes(
                        tid,
                        _bytes(qkv.unsafe_offset(row * conv_dim + c)),
                        KD * _F16_BYTES,
                        _bytes(
                            _any(plan.qk16).unsafe_offset(lp * qk + part * KD)
                        ),
                    )
                    _submit_bytes(
                        tid,
                        _bytes(conv_weight.unsafe_offset(c * K)),
                        KD * K * _F16_BYTES,
                        _bytes(
                            _any(plan.qkw16).unsafe_offset(
                                (lp * qk + part * KD) * K
                            )
                        ),
                    )
                    _submit_bytes(
                        tid,
                        _bytes(
                            conv_pool.unsafe_offset(
                                (slot * conv_stride + c) * _WINDOW
                            )
                        ),
                        KD * _WINDOW * _F32_BYTES,
                        _bytes(
                            _any(plan.qkwin).unsafe_offset(
                                lp * _window_floats(qk) + part * KD * _WINDOW
                            )
                        ),
                    )
            for u in range(plan.u0, plan.u1):
                var s = u // plan.nv
                var h = u % plan.nv
                var i = u - plan.u0
                var row = Int(row_offsets.unsafe_load(s))
                var slot = Int(conv_rows.unsafe_load(s))
                var c = 2 * plan.key_dim + h * VD
                _submit_bytes(
                    tid,
                    _bytes(qkv.unsafe_offset(row * conv_dim + c)),
                    VD * _F16_BYTES,
                    _bytes(_any(plan.v16).unsafe_offset(i * VD)),
                )
                _submit_bytes(
                    tid,
                    _bytes(conv_weight.unsafe_offset(c * K)),
                    VD * K * _F16_BYTES,
                    _bytes(_any(plan.vw16).unsafe_offset(i * VD * K)),
                )
                _submit_bytes(
                    tid,
                    _bytes(
                        conv_pool.unsafe_offset(
                            (slot * conv_stride + c) * _WINDOW
                        )
                    ),
                    VD * _WINDOW * _F32_BYTES,
                    _bytes(
                        _any(plan.vwin).unsafe_offset(i * _window_floats(VD))
                    ),
                )
                _submit_bytes(
                    tid,
                    _bytes(z.unsafe_offset(row * plan.value_dim + h * VD)),
                    VD * _F16_BYTES,
                    _bytes(_any(plan.z16).unsafe_offset(i * VD)),
                )
            _ = hexagon_dm_wait()
        elif Int(tid) < COMPUTE_THREADS:
            for u in range(plan.u0 + Int(tid), plan.u1, COMPUTE_THREADS):
                var slot = Int(recurrent_rows.unsafe_load(u // plan.nv))
                _submit_bytes(
                    tid,
                    _bytes(
                        recurrent_pool.unsafe_offset(
                            (slot * plan.nv + u % plan.nv) * KD * VD
                        )
                    ),
                    KD * VD * _F32_BYTES,
                    _bytes(
                        _any(plan.state).unsafe_offset((u - plan.u0) * KD * VD)
                    ),
                )
    sync_threads(tid)


@__llvm_metadata(`llvm.hexagon_hvx`)
def _widen(
    src: Pointer[Float16, MutUnsafeAnyOrigin],
    dst: Pointer[Float32, MutUnsafeAnyOrigin],
    count: Int,
):
    """Widens `count` (a multiple of 64) fp16 values exactly; `src` is vector
    aligned."""
    for c in range(0, count, _PIECE):
        dst.unsafe_store(
            c,
            _widen_f16(
                src.unsafe_load[width=_PIECE, alignment=HVX_VECTOR_SIZE](c)
            ),
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _conv_piece(
    x16: Pointer[Float16, MutUnsafeAnyOrigin],
    x32: Pointer[Float32, MutUnsafeAnyOrigin],
    w16: Pointer[Float16, MutUnsafeAnyOrigin],
    w32: Pointer[Float32, MutUnsafeAnyOrigin],
    window: Pointer[Float32, MutUnsafeAnyOrigin],
    conv_out: Pointer[Float32, MutUnsafeAnyOrigin],
    width: Int,
    c: Int,
):
    """Convolves channels `[c, c + 64)` of a `width`-channel block for the
    step's one token, rewrites their window in place, and applies `silu`."""
    comptime K = DECODE_CORE_KERNEL_SIZE
    _widen(x16.unsafe_offset(c), x32.unsafe_offset(c), _PIECE)
    _widen(w16.unsafe_offset(c * K), w32.unsafe_offset(c * K), _PIECE * K)
    _conv1d_seq_edges[WRITE_STATE=True](
        conv_out, x32, window, w32, width, c, c + _PIECE, 1
    )
    comptime for half in range(_PIECE // _L):
        var at = c + half * _L
        var x = conv_out.unsafe_load[width=_L](at)
        conv_out.unsafe_store(at, x * _sigmoid(x))


@always_inline
def _gates_lanes(
    a: _F32x, dt_bias: _F32x, a_log: _F32x, b: _F32x
) -> Tuple[_F32x, _F32x]:
    """Per lane, the decay then the beta of `a`, `dt_bias`, `a_log` and `b`.

    `decay = exp(-exp(A_log) * softplus(a + dt_bias))` with `gdn.py`'s
    softplus: `x` above `SOFTPLUS_LINEAR_ABOVE`, else `log(1 + exp(x))`,
    taken as `max(x, 0) + log1p(exp(-|x|))`. `log1p(e)` for `e` in (0, 1]
    is `2 atanh(e / (2 + e))`, whose series converges within fp32 rounding
    by the `s^11` term.
    """
    var x = a + dt_bias
    var e = exp_approx_fp32(-max(x, -x))
    var s = e * rcp_approx_fp32(e + 2.0)
    var s2 = s * s
    var series = s * (
        1.0
        + s2
        * (
            1.0 / 3.0
            + s2 * (1.0 / 5.0 + s2 * (1.0 / 7.0 + s2 * (1.0 / 9.0 + s2 / 11.0)))
        )
    )
    var softplus = max(x, _F32x(0)) + 2.0 * series
    softplus = x.gt(splat_f32(SOFTPLUS_LINEAR_ABOVE)).select(x, softplus)
    var rate = exp_approx_fp32(a_log)
    return (exp_approx_fp32(-(rate * softplus)), _sigmoid(b))


@__llvm_metadata(`llvm.hexagon_hvx`)
def _gates(
    gates: Pointer[Float32, MutUnsafeAnyOrigin],
    a: Float32,
    dt_bias: Float32,
    a_log: Float32,
    b: Float32,
):
    """Writes one unit's decay, then its beta, each across a vector."""
    var r = _gates_lanes(
        splat_f32(a), splat_f32(dt_bias), splat_f32(a_log), splat_f32(b)
    )
    gates.unsafe_store(0, r[0])
    gates.unsafe_store(_L, r[1])


@inline(.never)
def _stage_conv[
    KD: Int, VD: Int
](
    plan: _Plan,
    a: Pointer[Float16, MutUnsafeAnyOrigin],
    b: Pointer[Float16, MutUnsafeAnyOrigin],
    dt_bias: Pointer[Float16, MutUnsafeAnyOrigin],
    a_log: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    """Stage 1: conv, `silu` and the new windows in 64-channel pieces; each
    unit's decay and beta."""
    comptime K = DECODE_CORE_KERNEL_SIZE
    comptime qk = 2 * KD
    comptime QK_PIECES = qk // _PIECE
    comptime V_PIECES = VD // _PIECE
    var tid = UInt32(npu_thread_idx())
    if Int(tid) < COMPUTE_THREADS and plan.units() > 0:
        var qk_pieces = plan.pairs() * QK_PIECES
        var total = qk_pieces + plan.units() * V_PIECES
        for piece in range(Int(tid), total, COMPUTE_THREADS):
            if piece < qk_pieces:
                var lp = piece // QK_PIECES
                _conv_piece(
                    _any(plan.qk16).unsafe_offset(lp * qk),
                    _any(plan.qk32).unsafe_offset(lp * qk),
                    _any(plan.qkw16).unsafe_offset(lp * qk * K),
                    _any(plan.qkw32).unsafe_offset(lp * qk * K),
                    _any(plan.qkwin).unsafe_offset(lp * _window_floats(qk)),
                    _any(plan.qkout).unsafe_offset(lp * qk),
                    qk,
                    (piece % QK_PIECES) * _PIECE,
                )
            else:
                var i = (piece - qk_pieces) // V_PIECES
                _conv_piece(
                    _any(plan.v16).unsafe_offset(i * VD),
                    _any(plan.v32).unsafe_offset(i * VD),
                    _any(plan.vw16).unsafe_offset(i * VD * K),
                    _any(plan.vw32).unsafe_offset(i * VD * K),
                    _any(plan.vwin).unsafe_offset(i * _window_floats(VD)),
                    _any(plan.vout).unsafe_offset(i * VD),
                    VD,
                    ((piece - qk_pieces) % V_PIECES) * _PIECE,
                )
        for u in range(plan.u0 + Int(tid), plan.u1, COMPUTE_THREADS):
            var h = u % plan.nv
            var at = Int(row_offsets.unsafe_load(u // plan.nv)) * plan.nv + h
            _gates(
                _any(plan.gates).unsafe_offset((u - plan.u0) * 2 * _L),
                a.unsafe_load(at).cast[DType.float32](),
                dt_bias.unsafe_load(h).cast[DType.float32](),
                a_log.unsafe_load(h).cast[DType.float32](),
                b.unsafe_load(at).cast[DType.float32](),
            )
        if tid == 0:
            _widen(_any(plan.normw16), _any(plan.normw32), VD)
    sync_threads(tid)


@always_inline
def _submit_owned_qk_windows[
    MapT: StateMap, //, KD: Int, deferred: Bool = False
](
    qkwin: Pointer[Float32, MutUnsafeUntrackedOrigin],
    p0: Int,
    p1: Int,
    nv: Int,
    nk: Int,
    group: Int,
    key_dim: Int,
    conv_stride: Int,
    own_lo: Int,
    own_hi: Int,
    per_unit: Int,
    conv_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    conv_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    tid: UInt32,
    mut conv_map: MapT,
):
    """Submits the stores of the key heads' new windows in `qkwin` (pairs
    `[p0, p1)`) for the pairs this core owns (work range `[own_lo, own_hi)`)."""
    comptime qk = 2 * KD
    for p in range(p0, p1):
        var s = p // nk
        var kh = p % nk
        var owner = (s * nv + kh * group) * per_unit
        if owner < own_lo or owner >= own_hi:
            continue
        var slot = Int(conv_rows.unsafe_load(s))
        for part in range(2):
            var c = part * key_dim + kh * KD
            _submit_bytes(
                tid,
                _bytes(
                    _any(qkwin).unsafe_offset(
                        (p - p0) * _window_floats(qk) + part * KD * _WINDOW
                    )
                ),
                KD * _WINDOW * _F32_BYTES,
                _bytes(
                    state_at[deferred](
                        conv_pool,
                        conv_map,
                        slot,
                        conv_stride * _WINDOW,
                        c * _WINDOW,
                    )
                ),
            )


@always_inline
def _submit_owned_qk_windows[
    KD: Int
](
    plan: _Plan,
    conv_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    conv_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    tid: UInt32,
):
    """The owned key-head window stores of a unit plan: a pair belongs to the
    core holding the key head's first value head."""
    var no_map = NoRegionMap()
    _submit_owned_qk_windows[KD](
        plan.qkwin,
        plan.p0,
        plan.p1,
        plan.nv,
        plan.nk,
        plan.group,
        plan.key_dim,
        plan.conv_stride,
        plan.u0,
        plan.u1,
        1,
        conv_pool,
        conv_rows,
        tid,
        no_map,
    )


@inline(.never)
def _stage_prep[
    KD: Int, VD: Int, DEFER_QK: Bool = False
](
    plan: _Plan,
    conv_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    conv_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    """Stage 2: the DMA thread stores the windows this core owns; the compute
    threads broadcast each unit's query and key. With `DEFER_QK` the key
    windows wait for `_stage_store_windows`."""
    comptime qk = 2 * KD
    var tid = UInt32(npu_thread_idx())
    var conv_stride = plan.conv_stride
    if plan.units() > 0:
        if tid == DMA_THREAD:
            for u in range(plan.u0, plan.u1):
                var slot = Int(conv_rows.unsafe_load(u // plan.nv))
                var c = 2 * plan.key_dim + (u % plan.nv) * VD
                _submit_bytes(
                    tid,
                    _bytes(
                        _any(plan.vwin).unsafe_offset(
                            (u - plan.u0) * _window_floats(VD)
                        )
                    ),
                    VD * _WINDOW * _F32_BYTES,
                    _bytes(
                        conv_pool.unsafe_offset(
                            (slot * conv_stride + c) * _WINDOW
                        )
                    ),
                )
            comptime if not DEFER_QK:
                _submit_owned_qk_windows[KD](plan, conv_pool, conv_rows, tid)
            _ = hexagon_dm_wait()
        elif Int(tid) < COMPUTE_THREADS:
            for u in range(plan.u0 + Int(tid), plan.u1, COMPUTE_THREADS):
                var i = u - plan.u0
                var pair_qk = _any(plan.qkout).unsafe_offset(
                    (plan.pair_of(u) - plan.p0) * qk
                )
                var unit_gates = _any(plan.gates).unsafe_offset(i * 2 * _L)
                _recurrence_prep[KD](
                    pair_qk,
                    pair_qk.unsafe_offset(KD),
                    unit_gates,
                    unit_gates.unsafe_offset(_L),
                    _any(plan.q_splat).unsafe_offset(i * KD * _L),
                    _any(plan.k_splat).unsafe_offset(i * KD * _L),
                    _any(plan.scalars).unsafe_offset(i * _SCALARS * _L),
                    0,
                    1,
                )
            # The state loads this thread submitted in stage 0.
            _ = hexagon_dm_wait()
    sync_threads(tid)


@inline(.never)
def _stage_store_windows[
    KD: Int
](
    plan: _Plan,
    conv_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    conv_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    """The key heads' windows `_stage_prep[DEFER_QK=True]` left in `plan.qkwin`,
    stored by the DMA thread for the pairs this core owns. Runs after a global
    barrier; no thread sync, the DMA thread waits for its stores."""
    var tid = UInt32(npu_thread_idx())
    if tid != DMA_THREAD or plan.units() == 0:
        return
    _submit_owned_qk_windows[KD](plan, conv_pool, conv_rows, tid)
    _ = hexagon_dm_wait()


@inline(.never)
def _stage_recurrence[KD: Int, VD: Int](plan: _Plan):
    """Stage 3: the gated delta rule, one fp32 vector of a unit's state
    columns per piece."""
    comptime COLUMN_VECTORS = VD // _L
    var tid = UInt32(npu_thread_idx())
    if Int(tid) < COMPUTE_THREADS:
        for piece in range(
            Int(tid), plan.units() * COLUMN_VECTORS, COMPUTE_THREADS
        ):
            var i = piece // COLUMN_VECTORS
            _recurrence_tile[KD, VD](
                _any(plan.state).unsafe_offset(i * KD * VD),
                _any(plan.q_splat).unsafe_offset(i * KD * _L),
                _any(plan.k_splat).unsafe_offset(i * KD * _L),
                _any(plan.scalars).unsafe_offset(i * _SCALARS * _L),
                _any(plan.vout).unsafe_offset(i * VD),
                _any(plan.rec).unsafe_offset(i * VD),
                1,
                (piece % COLUMN_VECTORS) * _L,
            )
    sync_threads(tid)


@inline(.never)
def _stage_store[
    KD: Int, VD: Int
](
    plan: _Plan,
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    recurrent_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    recurrent_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    epsilon: Float32,
):
    """Stage 4: each compute thread stores its units' states, runs the gated
    norm and stores the fp16 output."""
    var tid = UInt32(npu_thread_idx())
    if Int(tid) < COMPUTE_THREADS:
        for u in range(plan.u0 + Int(tid), plan.u1, COMPUTE_THREADS):
            var s = u // plan.nv
            var h = u % plan.nv
            var i = u - plan.u0
            var slot = Int(recurrent_rows.unsafe_load(s))
            _submit_bytes(
                tid,
                _bytes(_any(plan.state).unsafe_offset(i * KD * VD)),
                KD * VD * _F32_BYTES,
                _bytes(
                    recurrent_pool.unsafe_offset((slot * plan.nv + h) * KD * VD)
                ),
            )
            _gated_rms_norm(
                _any(plan.rec).unsafe_offset(i * VD),
                _any(plan.z16).unsafe_offset(i * VD),
                _any(plan.normw32),
                _any(plan.normed).unsafe_offset(i * VD),
                VD,
                epsilon,
            )
            var row = Int(row_offsets.unsafe_load(s))
            _submit_bytes(
                tid,
                _bytes(_any(plan.normed).unsafe_offset(i * VD)),
                VD * _F16_BYTES,
                _bytes(output.unsafe_offset(row * plan.value_dim + h * VD)),
            )
        _ = hexagon_dm_wait()
    sync_threads(tid)


# The decode layer kernel's column-split T4 core: a work item is a (unit, 64-column
# half) of the state; the gated norm runs on every core afterwards. Key-head windows
# are stored after a global barrier (`_stage_store_windows_cols`).


comptime DECODE_CORE_T4_CORES: Int = 12
"""Cores the decode layer kernel's T4 core deals its work items over: at one
sequence the 6 value heads of a rank are 12 halves, one a core."""


@always_inline
def decode_core_cols_vtcm_bytes[
    KD: Int, VD: Int
](items: Int, units: Int, pairs: Int) -> Int:
    """Returns the stage VTCM one core of the column-split T4 core needs for
    `items` work items of `units` units reading `pairs` pairs (the key
    heads' windows are the caller's buffer, not counted)."""
    comptime qk = 2 * KD
    comptime K = DECODE_CORE_KERNEL_SIZE
    comptime P = _PIECE
    var pair_bytes = (
        _round(pairs * qk * _F16_BYTES)
        + _round(pairs * qk * _F32_BYTES)
        + _round(pairs * qk * K * _F16_BYTES)
        + _round(pairs * qk * K * _F32_BYTES)
        + _round(pairs * qk * _F32_BYTES)
    )
    var item_bytes = (
        _round(items * P * _F16_BYTES)
        + _round(items * P * _F32_BYTES)
        + _round(items * P * K * _F16_BYTES)
        + _round(items * P * K * _F32_BYTES)
        + _round(items * _window_floats(P) * _F32_BYTES)
        + _round(items * P * _F32_BYTES)
        + _round(items * KD * P * _F32_BYTES)
        + _round(items * P * _F32_BYTES)
    )
    var unit_bytes = (
        _round(units * 2 * _L * _F32_BYTES)
        + 2 * _round(units * KD * _L * _F32_BYTES)
        + _round(units * _SCALARS * _L * _F32_BYTES)
    )
    return pair_bytes + item_bytes + unit_bytes + _VTCM_SLACK


@always_inline
def decode_core_cols_bounds[
    VD: Int, num_cores: Int
](batch: Int, nv: Int) -> Tuple[Int, Int, Int]:
    """The most work items, units and pairs one core of the column-split T4 core
    takes at `batch` sequences (sized for the worst, capped spread)."""
    comptime H = VD // _PIECE
    comptime cores = min(DECODE_CORE_T4_CORES, num_cores)
    var items = ceildiv(batch * nv * H, cores)
    var units = ceildiv(items, H) + 1
    return (items, units, units + 1)


@fieldwise_init
struct _ColPlan(TrivialRegisterPassable):
    """One core's work items and VTCM for the column-split T4 core: items
    `[w0, w1)` are `unit * H + half`, units `[u0, u1)` and pairs `[p0, p1)` the
    ones they cover; `qkwin` is the caller's."""

    var nv: Int
    var nk: Int
    var group: Int
    var key_dim: Int
    var value_dim: Int
    var conv_dim: Int
    var conv_stride: Int
    var w0: Int
    var w1: Int
    var u0: Int
    var u1: Int
    var p0: Int
    var p1: Int
    var qk16: Pointer[Float16, MutUnsafeUntrackedOrigin]
    var qk32: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var qkw16: Pointer[Float16, MutUnsafeUntrackedOrigin]
    var qkw32: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var qkwin: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var qkout: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var v16: Pointer[Float16, MutUnsafeUntrackedOrigin]
    var v32: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var vw16: Pointer[Float16, MutUnsafeUntrackedOrigin]
    var vw32: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var vwin: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var vout: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var gates: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var q_splat: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var k_splat: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var scalars: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var state: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var rec: Pointer[Float32, MutUnsafeUntrackedOrigin]

    @always_inline
    def items(self) -> Int:
        return self.w1 - self.w0

    @always_inline
    def units(self) -> Int:
        return self.u1 - self.u0

    @always_inline
    def pairs(self) -> Int:
        return self.p1 - self.p0

    @always_inline
    def pair_of(self, u: Int) -> Int:
        """The (sequence, key head) pair unit `u` reads."""
        return (u // self.nv) * self.nk + (u % self.nv) // self.group


@always_inline
def _col_plan[
    KD: Int, VD: Int, num_cores: Int
](
    batch: Int,
    nv: Int,
    nk: Int,
    qkwin: Pointer[Float32, MutUnsafeUntrackedOrigin],
    conv_stride: Int = 0,
) -> _ColPlan:
    """This core's share of the column-split T4 core. `qkwin` holds `pairs()`
    key-head windows and must outlive the stages up to
    `_stage_store_windows_cols`."""
    comptime H = VD // _PIECE
    comptime P = _PIECE
    comptime qk = 2 * KD
    comptime K = DECODE_CORE_KERNEL_SIZE
    comptime spread = min(DECODE_CORE_T4_CORES, num_cores)
    comptime assert VD % _PIECE == 0, "VD must be whole 64-column halves"
    # The cap saves duplicated key-head conv work only while there are fewer
    # units than cores. From there it leaves cores idle (8 halves a core at
    # batch 8 against 6 over all of them), so the items deal over every core.
    var cores = spread if batch * nv < num_cores else num_cores
    var group = nv // nk
    var key_dim = nk * KD
    var value_dim = nv * VD
    var core = Int(npu_core_idx())
    var w0 = 0
    var w1 = 0
    if core < cores:
        var r = split_range(core, batch * nv * H, cores)
        w0 = r[0]
        w1 = r[1]
    var u0 = 0
    var u1 = 0
    var p0 = 0
    var p1 = 0
    if w1 > w0:
        u0 = w0 // H
        u1 = (w1 - 1) // H + 1
        p0 = (u0 // nv) * nk + (u0 % nv) // group
        p1 = ((u1 - 1) // nv) * nk + ((u1 - 1) % nv) // group + 1
    var n_items = max(w1 - w0, 1)
    var n_units = max(u1 - u0, 1)
    var n_pairs = max(p1 - p0, 1)
    var vtcm = VTCMAllocator()
    var qk16 = vtcm.alloc[Float16](n_pairs * qk).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var qk32 = vtcm.alloc[Float32](n_pairs * qk).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var qkw16 = vtcm.alloc[Float16](n_pairs * qk * K).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var qkw32 = vtcm.alloc[Float32](n_pairs * qk * K).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var qkout = vtcm.alloc[Float32](n_pairs * qk).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var v16 = vtcm.alloc[Float16](n_items * P).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var v32 = vtcm.alloc[Float32](n_items * P).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var vw16 = vtcm.alloc[Float16](n_items * P * K).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var vw32 = vtcm.alloc[Float32](n_items * P * K).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var vwin = vtcm.alloc[Float32](
        n_items * _window_floats(P)
    ).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var vout = vtcm.alloc[Float32](n_items * P).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var state = vtcm.alloc[Float32](n_items * KD * P).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var rec = vtcm.alloc[Float32](n_items * P).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var gates = vtcm.alloc[Float32](n_units * 2 * _L).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var q_splat = vtcm.alloc[Float32](n_units * KD * _L).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var k_splat = vtcm.alloc[Float32](n_units * KD * _L).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var scalars = vtcm.alloc[Float32](
        n_units * _SCALARS * _L
    ).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    return _ColPlan(
        nv,
        nk,
        group,
        key_dim,
        value_dim,
        2 * key_dim + value_dim,
        conv_stride if conv_stride > 0 else 2 * key_dim + value_dim,
        w0,
        w1,
        u0,
        u1,
        p0,
        p1,
        qk16,
        qk32,
        qkw16,
        qkw32,
        qkwin,
        qkout,
        v16,
        v32,
        vw16,
        vw32,
        vwin,
        vout,
        gates,
        q_splat,
        k_splat,
        scalars,
        state,
        rec,
    )


@inline(.never)
def _stage_load_cols[
    KD: Int, VD: Int
](
    plan: _ColPlan,
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    conv_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    conv_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    conv_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    recurrent_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    recurrent_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    """Stage 0: the DMA thread stages the pairs' and items' channels, taps and
    windows; each compute thread submits its items' `[KD, 64]` state loads."""
    comptime H = VD // _PIECE
    comptime P = _PIECE
    comptime K = DECODE_CORE_KERNEL_SIZE
    comptime qk = 2 * KD
    var tid = UInt32(npu_thread_idx())
    var conv_dim = plan.conv_dim
    var conv_stride = plan.conv_stride
    if plan.items() > 0:
        if tid == DMA_THREAD:
            for p in range(plan.p0, plan.p1):
                var s = p // plan.nk
                var kh = p % plan.nk
                var lp = p - plan.p0
                var row = Int(row_offsets.unsafe_load(s))
                var slot = Int(conv_rows.unsafe_load(s))
                for part in range(2):
                    var c = part * plan.key_dim + kh * KD
                    _submit_bytes(
                        tid,
                        _bytes(qkv.unsafe_offset(row * conv_dim + c)),
                        KD * _F16_BYTES,
                        _bytes(
                            _any(plan.qk16).unsafe_offset(lp * qk + part * KD)
                        ),
                    )
                    _submit_bytes(
                        tid,
                        _bytes(conv_weight.unsafe_offset(c * K)),
                        KD * K * _F16_BYTES,
                        _bytes(
                            _any(plan.qkw16).unsafe_offset(
                                (lp * qk + part * KD) * K
                            )
                        ),
                    )
                    _submit_bytes(
                        tid,
                        _bytes(
                            conv_pool.unsafe_offset(
                                (slot * conv_stride + c) * _WINDOW
                            )
                        ),
                        KD * _WINDOW * _F32_BYTES,
                        _bytes(
                            _any(plan.qkwin).unsafe_offset(
                                lp * _window_floats(qk) + part * KD * _WINDOW
                            )
                        ),
                    )
            for w in range(plan.w0, plan.w1):
                var u = w // H
                var s = u // plan.nv
                var i = w - plan.w0
                var row = Int(row_offsets.unsafe_load(s))
                var slot = Int(conv_rows.unsafe_load(s))
                var c = 2 * plan.key_dim + (u % plan.nv) * VD + (w % H) * P
                _submit_bytes(
                    tid,
                    _bytes(qkv.unsafe_offset(row * conv_dim + c)),
                    P * _F16_BYTES,
                    _bytes(_any(plan.v16).unsafe_offset(i * P)),
                )
                _submit_bytes(
                    tid,
                    _bytes(conv_weight.unsafe_offset(c * K)),
                    P * K * _F16_BYTES,
                    _bytes(_any(plan.vw16).unsafe_offset(i * P * K)),
                )
                _submit_bytes(
                    tid,
                    _bytes(
                        conv_pool.unsafe_offset(
                            (slot * conv_stride + c) * _WINDOW
                        )
                    ),
                    P * _WINDOW * _F32_BYTES,
                    _bytes(
                        _any(plan.vwin).unsafe_offset(i * _window_floats(P))
                    ),
                )
            _ = hexagon_dm_wait()
        elif Int(tid) < COMPUTE_THREADS:
            for w in range(plan.w0 + Int(tid), plan.w1, COMPUTE_THREADS):
                var u = w // H
                var slot = Int(recurrent_rows.unsafe_load(u // plan.nv))
                _submit_rows(
                    tid,
                    _bytes(
                        recurrent_pool.unsafe_offset(
                            (slot * plan.nv + u % plan.nv) * KD * VD
                            + (w % H) * P
                        )
                    ),
                    _bytes(
                        _any(plan.state).unsafe_offset((w - plan.w0) * KD * P)
                    ),
                    KD,
                    P * _F32_BYTES,
                    P * _F32_BYTES,
                    VD * _F32_BYTES,
                )
    sync_threads(tid)


@inline(.never)
def _stage_conv_cols[
    KD: Int, VD: Int
](
    plan: _ColPlan,
    a: Pointer[Float16, MutUnsafeAnyOrigin],
    b: Pointer[Float16, MutUnsafeAnyOrigin],
    dt_bias: Pointer[Float16, MutUnsafeAnyOrigin],
    a_log: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    """Stage 1: the pairs' query and key conv in 64-channel pieces, one
    piece per item's value channels, `silu` and the new windows; each
    unit's decay and beta."""
    comptime P = _PIECE
    comptime K = DECODE_CORE_KERNEL_SIZE
    comptime qk = 2 * KD
    comptime QK_PIECES = qk // _PIECE
    var tid = UInt32(npu_thread_idx())
    if Int(tid) < COMPUTE_THREADS and plan.items() > 0:
        var qk_pieces = plan.pairs() * QK_PIECES
        var total = qk_pieces + plan.items()
        for piece in range(Int(tid), total, COMPUTE_THREADS):
            if piece < qk_pieces:
                var lp = piece // QK_PIECES
                _conv_piece(
                    _any(plan.qk16).unsafe_offset(lp * qk),
                    _any(plan.qk32).unsafe_offset(lp * qk),
                    _any(plan.qkw16).unsafe_offset(lp * qk * K),
                    _any(plan.qkw32).unsafe_offset(lp * qk * K),
                    _any(plan.qkwin).unsafe_offset(lp * _window_floats(qk)),
                    _any(plan.qkout).unsafe_offset(lp * qk),
                    qk,
                    (piece % QK_PIECES) * _PIECE,
                )
            else:
                var i = piece - qk_pieces
                _conv_piece(
                    _any(plan.v16).unsafe_offset(i * P),
                    _any(plan.v32).unsafe_offset(i * P),
                    _any(plan.vw16).unsafe_offset(i * P * K),
                    _any(plan.vw32).unsafe_offset(i * P * K),
                    _any(plan.vwin).unsafe_offset(i * _window_floats(P)),
                    _any(plan.vout).unsafe_offset(i * P),
                    P,
                    0,
                )
        for u in range(plan.u0 + Int(tid), plan.u1, COMPUTE_THREADS):
            var h = u % plan.nv
            var at = Int(row_offsets.unsafe_load(u // plan.nv)) * plan.nv + h
            _gates(
                _any(plan.gates).unsafe_offset((u - plan.u0) * 2 * _L),
                a.unsafe_load(at).cast[DType.float32](),
                dt_bias.unsafe_load(h).cast[DType.float32](),
                a_log.unsafe_load(h).cast[DType.float32](),
                b.unsafe_load(at).cast[DType.float32](),
            )
    sync_threads(tid)


@inline(.never)
def _stage_prep_cols[
    KD: Int, VD: Int
](
    plan: _ColPlan,
    conv_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    conv_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    """Stage 2: the DMA thread stores the items' value windows; the compute threads
    broadcast each unit's query and key. Key-head windows wait for
    `_stage_store_windows_cols`."""
    comptime H = VD // _PIECE
    comptime P = _PIECE
    comptime qk = 2 * KD
    var tid = UInt32(npu_thread_idx())
    if plan.items() > 0:
        if tid == DMA_THREAD:
            for w in range(plan.w0, plan.w1):
                var u = w // H
                var slot = Int(conv_rows.unsafe_load(u // plan.nv))
                var c = 2 * plan.key_dim + (u % plan.nv) * VD + (w % H) * P
                _submit_bytes(
                    tid,
                    _bytes(
                        _any(plan.vwin).unsafe_offset(
                            (w - plan.w0) * _window_floats(P)
                        )
                    ),
                    P * _WINDOW * _F32_BYTES,
                    _bytes(
                        conv_pool.unsafe_offset(
                            (slot * plan.conv_stride + c) * _WINDOW
                        )
                    ),
                )
            _ = hexagon_dm_wait()
        elif Int(tid) < COMPUTE_THREADS:
            for u in range(plan.u0 + Int(tid), plan.u1, COMPUTE_THREADS):
                var i = u - plan.u0
                var pair_qk = _any(plan.qkout).unsafe_offset(
                    (plan.pair_of(u) - plan.p0) * qk
                )
                var unit_gates = _any(plan.gates).unsafe_offset(i * 2 * _L)
                _recurrence_prep[KD](
                    pair_qk,
                    pair_qk.unsafe_offset(KD),
                    unit_gates,
                    unit_gates.unsafe_offset(_L),
                    _any(plan.q_splat).unsafe_offset(i * KD * _L),
                    _any(plan.k_splat).unsafe_offset(i * KD * _L),
                    _any(plan.scalars).unsafe_offset(i * _SCALARS * _L),
                    0,
                    1,
                )
            # The state loads this thread submitted in stage 0.
            _ = hexagon_dm_wait()
    sync_threads(tid)


@inline(.never)
def _stage_recurrence_cols[KD: Int, VD: Int](plan: _ColPlan):
    """Stage 3: the gated delta rule on each item's `[KD, 64]` state, one
    fp32 vector of columns per piece."""
    comptime H = VD // _PIECE
    comptime P = _PIECE
    comptime COLUMN_VECTORS = P // _L
    var tid = UInt32(npu_thread_idx())
    if Int(tid) < COMPUTE_THREADS:
        for piece in range(
            Int(tid), plan.items() * COLUMN_VECTORS, COMPUTE_THREADS
        ):
            var i = piece // COLUMN_VECTORS
            var ui = (plan.w0 + i) // H - plan.u0
            _recurrence_tile[KD, P](
                _any(plan.state).unsafe_offset(i * KD * P),
                _any(plan.q_splat).unsafe_offset(ui * KD * _L),
                _any(plan.k_splat).unsafe_offset(ui * KD * _L),
                _any(plan.scalars).unsafe_offset(ui * _SCALARS * _L),
                _any(plan.vout).unsafe_offset(i * P),
                _any(plan.rec).unsafe_offset(i * P),
                1,
                (piece % COLUMN_VECTORS) * _L,
            )
    sync_threads(tid)


@inline(.never)
def _stage_store_cols[
    KD: Int, VD: Int
](
    plan: _ColPlan,
    rec_out: Pointer[Float32, MutUnsafeAnyOrigin],
    recurrent_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    recurrent_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    """Stage 4: each compute thread stores its items' state halves and their
    fp32 recurrence output into `rec_out [T, nv * VD]` (the gated norm runs
    after the layer's barrier, `_stage_gated_norm_rows`)."""
    comptime H = VD // _PIECE
    comptime P = _PIECE
    var tid = UInt32(npu_thread_idx())
    if Int(tid) < COMPUTE_THREADS:
        for w in range(plan.w0 + Int(tid), plan.w1, COMPUTE_THREADS):
            var u = w // H
            var s = u // plan.nv
            var h = u % plan.nv
            var i = w - plan.w0
            var col = (w % H) * P
            var slot = Int(recurrent_rows.unsafe_load(s))
            _submit_rows(
                tid,
                _bytes(_any(plan.state).unsafe_offset(i * KD * P)),
                _bytes(
                    recurrent_pool.unsafe_offset(
                        (slot * plan.nv + h) * KD * VD + col
                    )
                ),
                KD,
                P * _F32_BYTES,
                VD * _F32_BYTES,
                P * _F32_BYTES,
            )
            var row = Int(row_offsets.unsafe_load(s))
            _submit_bytes(
                tid,
                _bytes(_any(plan.rec).unsafe_offset(i * P)),
                P * _F32_BYTES,
                _bytes(
                    rec_out.unsafe_offset(row * plan.value_dim + h * VD + col)
                ),
            )
        _ = hexagon_dm_wait()
    sync_threads(tid)


@inline(.never)
def _stage_store_windows_cols[
    KD: Int, VD: Int
](
    plan: _ColPlan,
    conv_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    conv_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    """The key heads' new windows in `plan.qkwin`, stored by the DMA thread for the
    pairs this core owns; same contract as `_stage_store_windows` (runs after a
    global barrier, no thread sync)."""
    var tid = UInt32(npu_thread_idx())
    if tid != DMA_THREAD or plan.items() == 0:
        return
    var no_map = NoRegionMap()
    _submit_owned_qk_windows[KD](
        plan.qkwin,
        plan.p0,
        plan.p1,
        plan.nv,
        plan.nk,
        plan.group,
        plan.key_dim,
        plan.conv_stride,
        plan.w0,
        plan.w1,
        VD // _PIECE,
        conv_pool,
        conv_rows,
        tid,
        no_map,
    )
    _ = hexagon_dm_wait()


@inline(.never)
def _stage_gated_norm_rows[
    VD: Int
](
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    rec: Pointer[Float32, MutUnsafeAnyOrigin],
    z: Pointer[Float16, MutUnsafeAnyOrigin],
    norm_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    heads: Int,
    epsilon: Float32,
):
    """The gated norm of `heads` contiguous `VD`-wide heads: `rec` fp32 and `z` fp16
    in DDR, fp16 result into `normed` (the next GEMV's prestaged A). Every core
    does every head; HVX threads only."""
    var tid = UInt32(npu_thread_idx())
    if Int(tid) >= COMPUTE_THREADS:
        return
    var vtcm = VTCMAllocator()
    var rec_v = vtcm.alloc[Float32](heads * VD).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var z_v = vtcm.alloc[Float16](heads * VD).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var w16 = vtcm.alloc[Float16](VD).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var w32 = vtcm.alloc[Float32](VD).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    if tid == 0:
        _submit_bytes(
            tid, _bytes(rec), heads * VD * _F32_BYTES, _bytes(_any(rec_v))
        )
        _submit_bytes(
            tid, _bytes(z), heads * VD * _F16_BYTES, _bytes(_any(z_v))
        )
        _submit_bytes(
            tid, _bytes(norm_weight), VD * _F16_BYTES, _bytes(_any(w16))
        )
        _ = hexagon_dm_wait()
        _widen(_any(w16), _any(w32), VD)
    sync_hvx_threads(tid)
    for hd in range(Int(tid), heads, COMPUTE_THREADS):
        _gated_rms_norm(
            _any(rec_v).unsafe_offset(hd * VD),
            _any(z_v).unsafe_offset(hd * VD),
            _any(w32),
            normed.unsafe_offset(hd * VD),
            VD,
            epsilon,
        )
    sync_hvx_threads(tid)


def gated_delta_decode_core_kernel[
    KD: Int, VD: Int, num_cores: Int
](
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    z: Pointer[Float16, MutUnsafeAnyOrigin],
    a: Pointer[Float16, MutUnsafeAnyOrigin],
    b: Pointer[Float16, MutUnsafeAnyOrigin],
    conv_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    dt_bias: Pointer[Float16, MutUnsafeAnyOrigin],
    a_log: Pointer[Float16, MutUnsafeAnyOrigin],
    norm_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    conv_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    conv_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    recurrent_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    recurrent_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    num_value_heads: Int,
    num_key_heads: Int,
    epsilon: Float32,
    conv_stride: Int,
    trace: Pointer[UInt8, MutUnsafeAnyOrigin],
):
    """Device entry point; see the module docstring. Every core runs every
    stage and the barrier, with or without units. `trace` is the stamps' slot
    region (`GLM53_TRACE_BYTES`), never read in the default build."""
    var plan = _plan[KD, VD, num_cores](
        batch, num_value_heads, num_key_heads, conv_stride
    )
    glm53_stamp_open(trace)
    _stage_load[KD, VD](
        plan,
        qkv,
        z,
        conv_weight,
        norm_weight,
        conv_pool,
        conv_rows,
        recurrent_pool,
        recurrent_rows,
        row_offsets,
    )
    glm53_stamp(ST_GDN_LOAD)
    # Every core has staged the key heads' windows as they were before any
    # core stores a new one.
    global_barrier[num_cores]()
    glm53_stamp(ST_GDN_BAR)
    _stage_conv[KD, VD](plan, a, b, dt_bias, a_log, row_offsets)
    glm53_stamp(ST_GDN_CONV)
    _stage_prep[KD, VD](plan, conv_pool, conv_rows)
    glm53_stamp(ST_GDN_PREP)
    _stage_recurrence[KD, VD](plan)
    glm53_stamp(ST_GDN_RECUR)
    _stage_store[KD, VD](
        plan, output, recurrent_pool, recurrent_rows, row_offsets, epsilon
    )
    glm53_stamp(ST_GDN_STORE)
    glm53_stamp_close()


def gated_delta_decode_core_npu[
    KD: Int, VD: Int, num_cores: Int = DRAGONFLY_NUM_CORES
](
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    z: Pointer[Float16, MutUnsafeAnyOrigin],
    a: Pointer[Float16, MutUnsafeAnyOrigin],
    b: Pointer[Float16, MutUnsafeAnyOrigin],
    conv_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    dt_bias: Pointer[Float16, MutUnsafeAnyOrigin],
    a_log: Pointer[Float16, MutUnsafeAnyOrigin],
    norm_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    conv_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    conv_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    recurrent_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    recurrent_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    num_value_heads: Int,
    num_key_heads: Int,
    epsilon: Float32,
    ctx: DeviceContext,
    conv_stride: Int = 0,
) raises:
    """Runs one decode step of the Gated DeltaNet state path, one launch over
    `num_cores` cores.

    Every tensor is row-major and contiguous. Sequence `s` is row
    `row_offsets[s]` of `qkv [T, conv_dim]` (`Q | K | V`, each head-major),
    `z [T, nv * VD]`, `a [T, nv]`, `b [T, nv]` and the output
    `[T, nv * VD]`; `conv_weight` is `[conv_dim, 4]`, `dt_bias` and `a_log`
    `[nv]`, `norm_weight [VD]`, all fp16. `conv_pool [rows, conv_dim, 3]`
    and `recurrent_pool [rows, nv, KD, VD]` are fp32, read and written at
    rows `conv_rows[s]` and `recurrent_rows[s]`.

    Parameters:
        KD: The key head dim.
        VD: The value head dim, one fp32 vector of columns per compute
            thread at most.
        num_cores: The cores to launch over.

    Args:
        output: The `[T, nv * VD]` normed and gated output.
        qkv: The `in_proj_qkv` output.
        z: The `in_proj_z` output.
        a: The `in_proj_a` output.
        b: The `in_proj_b` output.
        conv_weight: The conv taps.
        dt_bias: The decay's bias.
        a_log: The log of the decay rate.
        norm_weight: The per-head norm's gain.
        conv_pool: The conv-window pool.
        conv_rows: The `[batch]` conv-pool row of each sequence.
        recurrent_pool: The recurrent-state pool.
        recurrent_rows: The `[batch]` recurrent-pool row of each sequence.
        row_offsets: The `[batch + 1]` ragged offsets, one token apart.
        batch: The sequences, one token each.
        num_value_heads: The value heads, a multiple of `num_key_heads`.
        num_key_heads: The key heads.
        epsilon: The norm's epsilon.
        ctx: The device context.
        conv_stride: The conv pool's channel stride, or 0 for `conv_dim`.

    Raises:
        If the heads do not divide, the units of one core do not fit VTCM,
        or the launch fails.
    """
    comptime assert KD % _PIECE == 0 and VD % _PIECE == 0
    comptime assert VD // _L <= COMPUTE_THREADS
    if num_key_heads <= 0 or num_value_heads % num_key_heads != 0:
        raise Error(
            "gated_delta_decode_core: num_value_heads must be a multiple of"
            " num_key_heads"
        )
    if batch <= 0:
        return
    var units = ceildiv(batch * num_value_heads, num_cores)
    # A core's units span at most one more key head than they have units.
    var needed = decode_core_vtcm_bytes[KD, VD](units, units + 1)
    # A stamped build keeps the top of the VTCM for its state lines.
    if needed > DRAGONFLY_VTCM_BYTES - DRAGONFLY_STAMP_VTCM_RESERVE:
        raise Error(
            "gated_delta_decode_core: ",
            batch,
            " sequences need ",
            needed,
            " bytes of VTCM a core, over ",
            DRAGONFLY_VTCM_BYTES,
        )
    comptime kernel = gated_delta_decode_core_kernel[KD, VD, num_cores]
    var compiled = ctx.compile_function[kernel]()
    # The stamps' slot region: a device buffer under the measurement define.
    # In the default build the kernel never reads `trace`, so any buffer the
    # launch already holds stands in (the JIT wants a mapped pointer).
    comptime if DRAGONFLY_LAYER_STAMP:
        var trace_buf = ctx.enqueue_create_buffer[DType.uint8](
            GLM53_TRACE_BYTES
        )
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            compiled,
            output,
            qkv,
            z,
            a,
            b,
            conv_weight,
            dt_bias,
            a_log,
            norm_weight,
            conv_pool,
            conv_rows,
            recurrent_pool,
            recurrent_rows,
            row_offsets,
            batch,
            num_value_heads,
            num_key_heads,
            epsilon,
            conv_stride,
            trace_buf.unsafe_ptr().as_unsafe_any_origin(),
        )
        _ = trace_buf^
    else:
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            compiled,
            output,
            qkv,
            z,
            a,
            b,
            conv_weight,
            dt_bias,
            a_log,
            norm_weight,
            conv_pool,
            conv_rows,
            recurrent_pool,
            recurrent_rows,
            row_offsets,
            batch,
            num_value_heads,
            num_key_heads,
            epsilon,
            conv_stride,
            row_offsets.unsafe_bitcast[UInt8](),
        )
