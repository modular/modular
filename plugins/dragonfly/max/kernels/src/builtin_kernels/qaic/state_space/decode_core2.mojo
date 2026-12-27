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
"""The GDN decode layer's second-generation T4 core (G2 of the GDN decode
rewrite): the column-split core of `decode_core.mojo` (`_ColPlan`, one (unit."""

# TODO(lane S mc_exchange): exchange the gated norm's sum of squares with the
# partner core and all-gather the normed rows by multicast.

from qaic_max.qshim import hexagon_dm_wait
from qaic_max.sync import sync_threads
from qaic_max.target import npu_thread_idx

from ..glm53.kda_conv import _submit_bytes, _submit_rows
from .decode_core import (
    DECODE_CORE_KERNEL_SIZE,
    _ColPlan,
    _F16_BYTES,
    _F32_BYTES,
    _L,
    _PIECE,
    _WINDOW,
    _any,
    _bytes,
    _col_plan,
    _conv_piece,
    _gates,
    _round,
    _submit_owned_qk_windows,
    _window_floats,
)
from .deferred_state import NoRegionMap, StateMap, state_at
from .hvx import COMPUTE_THREADS, DMA_THREAD
from .recurrence import (
    _SCALARS,
    _recurrence_finish,
    _recurrence_prep_flat,
    _recurrence_rows_dots,
    _recurrence_rows_update,
)

comptime _AB_STRIDE: Int = 256
"""Halves between the units' `a`/`b` row buffers (`a` at 0, `b` at 128): one
row is at most 128 heads."""


@fieldwise_init
struct _Res2(TrivialRegisterPassable):
    """Pointers into the resident region, laid out by `_res2`."""

    var state: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var vwin: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var vw16: Pointer[Float16, MutUnsafeUntrackedOrigin]
    var qkwin: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var qkw16: Pointer[Float16, MutUnsafeUntrackedOrigin]
    var dt16: Pointer[Float16, MutUnsafeUntrackedOrigin]
    var al16: Pointer[Float16, MutUnsafeUntrackedOrigin]
    var ab16: Pointer[Float16, MutUnsafeUntrackedOrigin]
    var part: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var fac: Pointer[Float32, MutUnsafeUntrackedOrigin]


@always_inline
def _res2[
    KD: Int, VD: Int
](
    base: Pointer[UInt8, MutUnsafeUntrackedOrigin],
    items: Int,
    units: Int,
    pairs: Int,
) -> _Res2:
    """Lays the prefetch region out at `base` (128-byte aligned) for `items`
    work items, `units` units and `pairs` key-head pairs (each at least 1)."""
    comptime K = DECODE_CORE_KERNEL_SIZE
    comptime P = _PIECE
    comptime qk = 2 * KD
    var off = 0
    var o_state = off
    off += _round(items * KD * P * _F32_BYTES)
    var o_vwin = off
    off += _round(items * _window_floats(P) * _F32_BYTES)
    var o_vw16 = off
    off += _round(items * P * K * _F16_BYTES)
    var o_qkwin = off
    off += _round(pairs * _window_floats(qk) * _F32_BYTES)
    var o_qkw16 = off
    off += _round(pairs * qk * K * _F16_BYTES)
    var o_dt = off
    off += _AB_STRIDE * _F16_BYTES
    var o_al = off
    off += _AB_STRIDE * _F16_BYTES
    var o_ab = off
    off += _round(units * _AB_STRIDE * _F16_BYTES)
    var o_part = off
    off += _round(items * COMPUTE_THREADS * 2 * P * _F32_BYTES)
    var o_fac = off
    off += _round(items * COMPUTE_THREADS * P * _F32_BYTES)
    debug_assert(
        off == decode_core2_resident_bytes[KD, VD](items, units, pairs),
        "decode_core2: the resident layout and its size disagree",
    )
    return _Res2(
        base.unsafe_offset(o_state).unsafe_bitcast[Float32](),
        base.unsafe_offset(o_vwin).unsafe_bitcast[Float32](),
        base.unsafe_offset(o_vw16).unsafe_bitcast[Float16](),
        base.unsafe_offset(o_qkwin).unsafe_bitcast[Float32](),
        base.unsafe_offset(o_qkw16).unsafe_bitcast[Float16](),
        base.unsafe_offset(o_dt).unsafe_bitcast[Float16](),
        base.unsafe_offset(o_al).unsafe_bitcast[Float16](),
        base.unsafe_offset(o_ab).unsafe_bitcast[Float16](),
        base.unsafe_offset(o_part).unsafe_bitcast[Float32](),
        base.unsafe_offset(o_fac).unsafe_bitcast[Float32](),
    )


def decode_core2_resident_bytes[
    KD: Int, VD: Int
](items: Int, units: Int, pairs: Int) -> Int:
    """Bytes of the resident prefetch region one core needs for `items` work
    items over `units` units and `pairs` key-head pairs."""
    comptime K = DECODE_CORE_KERNEL_SIZE
    comptime P = _PIECE
    comptime qk = 2 * KD
    return (
        _round(items * KD * P * _F32_BYTES)
        + _round(items * _window_floats(P) * _F32_BYTES)
        + _round(items * P * K * _F16_BYTES)
        + _round(pairs * _window_floats(qk) * _F32_BYTES)
        + _round(pairs * qk * K * _F16_BYTES)
        + 2 * _AB_STRIDE * _F16_BYTES
        + _round(units * _AB_STRIDE * _F16_BYTES)
        + _round(items * COMPUTE_THREADS * 2 * P * _F32_BYTES)
        + _round(items * COMPUTE_THREADS * P * _F32_BYTES)
    )


@always_inline
def _res_of[
    KD: Int, VD: Int
](plan: _ColPlan, base: Pointer[UInt8, MutUnsafeUntrackedOrigin]) -> _Res2:
    """The prefetch region of this core's plan."""
    return _res2[KD, VD](
        base,
        max(plan.items(), 1),
        max(plan.units(), 1),
        max(plan.pairs(), 1),
    )


@always_inline
def _col_plan2[
    KD: Int, VD: Int, num_cores: Int
](
    batch: Int,
    nv: Int,
    nk: Int,
    base: Pointer[UInt8, MutUnsafeUntrackedOrigin],
    conv_stride: Int = 0,
) -> _ColPlan:
    """`_col_plan` with the buffers the prefetch fills (state, value and key
    windows, conv taps) pointing into the resident region at `base`
    (`_res2`); the remaining stage buffers are `_col_plan`'s."""
    var plan = _col_plan[KD, VD, num_cores](
        batch, nv, nk, base.unsafe_bitcast[Float32](), conv_stride
    )
    var r = _res_of[KD, VD](plan, base)
    plan.state = r.state
    plan.vwin = r.vwin
    plan.vw16 = r.vw16
    plan.qkwin = r.qkwin
    plan.qkw16 = r.qkw16
    return plan


@inline(.never)
def _prefetch_cols2[
    MapT: StateMap, //, KD: Int, VD: Int, deferred: Bool = False
](
    plan: _ColPlan,
    base: Pointer[UInt8, MutUnsafeUntrackedOrigin],
    conv_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    conv_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    conv_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    recurrent_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    recurrent_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    dt_bias: Pointer[Float16, MutUnsafeAnyOrigin],
    a_log: Pointer[Float16, MutUnsafeAnyOrigin],
    mut conv_map: MapT,
    mut rec_map: MapT,
):
    """Launch start, DMA thread only: submits the loads of everything the
    projections do not produce into the resident region, leaving them in
    flight; `_stage_load_cols2` waits (and, deferred, releases the maps)."""
    comptime H = VD // _PIECE
    comptime P = _PIECE
    comptime K = DECODE_CORE_KERNEL_SIZE
    comptime qk = 2 * KD
    var tid = UInt32(npu_thread_idx())
    if tid != DMA_THREAD or plan.items() <= 0:
        return
    var r = _res_of[KD, VD](plan, base)
    var conv_stride = plan.conv_stride
    for p in range(plan.p0, plan.p1):
        var s = p // plan.nk
        var kh = p % plan.nk
        var lp = p - plan.p0
        var slot = Int(conv_rows.unsafe_load(s))
        for part in range(2):
            var c = part * plan.key_dim + kh * KD
            _submit_bytes(
                tid,
                _bytes(conv_weight.unsafe_offset(c * K)),
                KD * K * _F16_BYTES,
                _bytes(_any(r.qkw16).unsafe_offset((lp * qk + part * KD) * K)),
            )
            _submit_bytes(
                tid,
                _bytes(
                    state_at[deferred](
                        conv_pool,
                        conv_map,
                        slot,
                        conv_stride * _WINDOW,
                        c * _WINDOW,
                    )
                ),
                KD * _WINDOW * _F32_BYTES,
                _bytes(
                    _any(r.qkwin).unsafe_offset(
                        lp * _window_floats(qk) + part * KD * _WINDOW
                    )
                ),
            )
    for w in range(plan.w0, plan.w1):
        var u = w // H
        var s = u // plan.nv
        var h = u % plan.nv
        var i = w - plan.w0
        var slot = Int(conv_rows.unsafe_load(s))
        var c = 2 * plan.key_dim + h * VD + (w % H) * P
        _submit_bytes(
            tid,
            _bytes(conv_weight.unsafe_offset(c * K)),
            P * K * _F16_BYTES,
            _bytes(_any(r.vw16).unsafe_offset(i * P * K)),
        )
        _submit_bytes(
            tid,
            _bytes(
                state_at[deferred](
                    conv_pool,
                    conv_map,
                    slot,
                    conv_stride * _WINDOW,
                    c * _WINDOW,
                )
            ),
            P * _WINDOW * _F32_BYTES,
            _bytes(_any(r.vwin).unsafe_offset(i * _window_floats(P))),
        )
        var rslot = Int(recurrent_rows.unsafe_load(s))
        _submit_rows(
            tid,
            _bytes(
                state_at[deferred](
                    recurrent_pool,
                    rec_map,
                    rslot,
                    plan.nv * KD * VD,
                    h * KD * VD + (w % H) * P,
                )
            ),
            _bytes(_any(r.state).unsafe_offset(i * KD * P)),
            KD,
            P * _F32_BYTES,
            P * _F32_BYTES,
            VD * _F32_BYTES,
        )
    _submit_bytes(
        tid,
        _bytes(dt_bias),
        plan.nv * _F16_BYTES,
        _bytes(_any(r.dt16)),
    )
    _submit_bytes(
        tid,
        _bytes(a_log),
        plan.nv * _F16_BYTES,
        _bytes(_any(r.al16)),
    )


@inline(.never)
def _stage_load_cols2[
    MapT: StateMap, //, KD: Int, VD: Int, deferred: Bool = False
](
    plan: _ColPlan,
    base: Pointer[UInt8, MutUnsafeUntrackedOrigin],
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    a: Pointer[Float16, MutUnsafeAnyOrigin],
    b: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    mut conv_map: MapT,
    mut rec_map: MapT,
):
    """Stage 0: the DMA thread stages the projections' outputs, query and key
    rows, value channels and `a`/`b` rows, waits them, the prefetch loads and
    the previous group's deferred stores, then releases its state maps."""
    comptime H = VD // _PIECE
    comptime P = _PIECE
    comptime qk = 2 * KD
    var tid = UInt32(npu_thread_idx())
    var conv_dim = plan.conv_dim
    if plan.items() > 0:
        if tid == DMA_THREAD:
            var r = _res_of[KD, VD](plan, base)
            for p in range(plan.p0, plan.p1):
                var s = p // plan.nk
                var kh = p % plan.nk
                var lp = p - plan.p0
                var row = Int(row_offsets.unsafe_load(s))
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
            for w in range(plan.w0, plan.w1):
                var u = w // H
                var s = u // plan.nv
                var i = w - plan.w0
                var row = Int(row_offsets.unsafe_load(s))
                var c = 2 * plan.key_dim + (u % plan.nv) * VD + (w % H) * P
                _submit_bytes(
                    tid,
                    _bytes(qkv.unsafe_offset(row * conv_dim + c)),
                    P * _F16_BYTES,
                    _bytes(_any(plan.v16).unsafe_offset(i * P)),
                )
            for u in range(plan.u0, plan.u1):
                var row = Int(row_offsets.unsafe_load(u // plan.nv))
                var ab = _any(r.ab16).unsafe_offset((u - plan.u0) * _AB_STRIDE)
                _submit_bytes(
                    tid,
                    _bytes(a.unsafe_offset(row * plan.nv)),
                    plan.nv * _F16_BYTES,
                    _bytes(ab),
                )
                _submit_bytes(
                    tid,
                    _bytes(b.unsafe_offset(row * plan.nv)),
                    plan.nv * _F16_BYTES,
                    _bytes(ab.unsafe_offset(_AB_STRIDE // 2)),
                )
    # Every core waits, items or not: a core idle in this group still owns
    # the previous group's deferred stores.
    if tid == DMA_THREAD:
        _ = hexagon_dm_wait()
        comptime if deferred:
            conv_map.release()
            rec_map.release()
    sync_threads(tid)


@inline(.never)
def _stage_conv_cols2[
    KD: Int, VD: Int
](plan: _ColPlan, base: Pointer[UInt8, MutUnsafeUntrackedOrigin]):
    """Stage 1: `_stage_conv_cols` with the gates' `a`, `b`, `dt_bias` and
    `A_log` read from the VTCM copies the DMA thread staged."""
    comptime P = _PIECE
    comptime K = DECODE_CORE_KERNEL_SIZE
    comptime qk = 2 * KD
    comptime QK_PIECES = qk // _PIECE
    var tid = UInt32(npu_thread_idx())
    if Int(tid) < COMPUTE_THREADS and plan.items() > 0:
        var r = _res_of[KD, VD](plan, base)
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
            var ab = _any(r.ab16).unsafe_offset((u - plan.u0) * _AB_STRIDE)
            _gates(
                _any(plan.gates).unsafe_offset((u - plan.u0) * 2 * _L),
                ab.unsafe_load(h).cast[DType.float32](),
                _any(r.dt16).unsafe_load(h).cast[DType.float32](),
                _any(r.al16).unsafe_load(h).cast[DType.float32](),
                ab.unsafe_offset(_AB_STRIDE // 2)
                .unsafe_load(h)
                .cast[DType.float32](),
            )
    sync_threads(tid)


@inline(.never)
def _stage_prep_cols2[KD: Int, VD: Int](plan: _ColPlan):
    """Stage 2: each unit's per-token scalars (`_recurrence_prep_flat`); the
    value windows are stored later, with the state, after `BAR_T4`."""
    comptime qk = 2 * KD
    var tid = UInt32(npu_thread_idx())
    if Int(tid) < COMPUTE_THREADS and plan.items() > 0:
        for u in range(plan.u0 + Int(tid), plan.u1, COMPUTE_THREADS):
            var i = u - plan.u0
            var pair_qk = _any(plan.qkout).unsafe_offset(
                (plan.pair_of(u) - plan.p0) * qk
            )
            var unit_gates = _any(plan.gates).unsafe_offset(i * 2 * _L)
            _recurrence_prep_flat[KD](
                pair_qk,
                pair_qk.unsafe_offset(KD),
                unit_gates,
                unit_gates.unsafe_offset(_L),
                _any(plan.scalars).unsafe_offset(i * _SCALARS * _L),
            )
    sync_threads(tid)


@inline(.never)
def _stage_recurrence_cols2[
    KD: Int, VD: Int
](plan: _ColPlan, base: Pointer[UInt8, MutUnsafeUntrackedOrigin]):
    """Stage 3: the one-token gated delta rule on each item's `[KD, 64]` state
    over every compute thread."""
    comptime H = VD // _PIECE
    comptime P = _PIECE
    comptime qk = 2 * KD
    comptime NT = COMPUTE_THREADS
    comptime ROWS = KD // NT
    comptime assert KD % (NT * 2) == 0, "key rows split evenly, two at a time"
    var tid = UInt32(npu_thread_idx())
    var t = Int(tid)
    var active = t < NT and plan.items() > 0
    var r = _res_of[KD, VD](plan, base)
    if active:
        for i in range(plan.items()):
            var u = (plan.w0 + i) // H
            var pair_qk = _any(plan.qkout).unsafe_offset(
                (plan.pair_of(u) - plan.p0) * qk
            )
            _recurrence_rows_dots[KD, P](
                _any(r.state).unsafe_offset(i * KD * P),
                pair_qk,
                pair_qk.unsafe_offset(KD),
                t * ROWS,
                (t + 1) * ROWS,
                _any(r.part).unsafe_offset((i * NT + t) * 2 * P),
            )
    sync_threads(tid)
    if active:
        for i in range(plan.items()):
            var ui = (plan.w0 + i) // H - plan.u0
            var u = plan.u0 + ui
            var pair_qk = _any(plan.qkout).unsafe_offset(
                (plan.pair_of(u) - plan.p0) * qk
            )
            var scalars = _any(plan.scalars).unsafe_offset(ui * _SCALARS * _L)
            var factor = _any(r.fac).unsafe_offset((i * NT + t) * P)
            _recurrence_finish[P, NT](
                _any(r.part).unsafe_offset(i * NT * 2 * P),
                scalars,
                _any(plan.vout).unsafe_offset(i * P),
                factor,
                _any(plan.rec).unsafe_offset(i * P),
                t == 0,
            )
            _recurrence_rows_update[KD, P](
                _any(r.state).unsafe_offset(i * KD * P),
                pair_qk.unsafe_offset(KD),
                scalars,
                factor,
                t * ROWS,
                (t + 1) * ROWS,
            )
    sync_threads(tid)


@inline(.never)
def _stage_store_cols2[
    KD: Int, VD: Int
](
    plan: _ColPlan,
    rec_out: Pointer[Float32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    wait: Bool = True,
):
    """Stage 4: the DMA thread stores each item's fp32 recurrence output into
    `rec_out [T, nv * VD]` (the gated norm runs after the layer's barrier)
    and waits unless `wait` is False (the next wait retires it)."""
    comptime H = VD // _PIECE
    comptime P = _PIECE
    var tid = UInt32(npu_thread_idx())
    if tid == DMA_THREAD and plan.items() > 0:
        for w in range(plan.w0, plan.w1):
            var u = w // H
            var s = u // plan.nv
            var h = u % plan.nv
            var i = w - plan.w0
            var row = Int(row_offsets.unsafe_load(s))
            _submit_bytes(
                tid,
                _bytes(_any(plan.rec).unsafe_offset(i * P)),
                P * _F32_BYTES,
                _bytes(
                    rec_out.unsafe_offset(
                        row * plan.value_dim + h * VD + (w % H) * P
                    )
                ),
            )
        if wait:
            _ = hexagon_dm_wait()
    sync_threads(tid)


@inline(.never)
def _stage_store_state_cols2[
    MapT: StateMap, //, KD: Int, VD: Int, deferred: Bool = False
](
    plan: _ColPlan,
    conv_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    conv_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    recurrent_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    recurrent_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    mut conv_map: MapT,
    mut rec_map: MapT,
    wait: Bool = True,
):
    """After the layer's `BAR_T4`, DMA thread only (the other threads return at
    once, so the `out_proj` GEMV runs under it): stores the items' state
    halves."""
    comptime H = VD // _PIECE
    comptime P = _PIECE
    var tid = UInt32(npu_thread_idx())
    if tid != DMA_THREAD or plan.items() <= 0:
        return
    for w in range(plan.w0, plan.w1):
        var u = w // H
        var s = u // plan.nv
        var h = u % plan.nv
        var i = w - plan.w0
        var slot = Int(conv_rows.unsafe_load(s))
        var rslot = Int(recurrent_rows.unsafe_load(s))
        _submit_rows(
            tid,
            _bytes(_any(plan.state).unsafe_offset(i * KD * P)),
            _bytes(
                state_at[deferred](
                    recurrent_pool,
                    rec_map,
                    rslot,
                    plan.nv * KD * VD,
                    h * KD * VD + (w % H) * P,
                )
            ),
            KD,
            P * _F32_BYTES,
            VD * _F32_BYTES,
            P * _F32_BYTES,
        )
        var c = 2 * plan.key_dim + h * VD + (w % H) * P
        _submit_bytes(
            tid,
            _bytes(_any(plan.vwin).unsafe_offset(i * _window_floats(P))),
            P * _WINDOW * _F32_BYTES,
            _bytes(
                state_at[deferred](
                    conv_pool,
                    conv_map,
                    slot,
                    plan.conv_stride * _WINDOW,
                    c * _WINDOW,
                )
            ),
        )
    _submit_owned_qk_windows[KD, deferred=deferred](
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
        H,
        conv_pool,
        conv_rows,
        tid,
        conv_map,
    )
    if wait:
        _ = hexagon_dm_wait()
        comptime if deferred:
            conv_map.release()
            rec_map.release()
