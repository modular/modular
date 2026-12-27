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
"""Differential test of the fused Gated DeltaNet decode step against the
separate ops it replaces.

`gated_delta_decode_core_npu` runs one decode step; the reference chains
the device conv (`gated_delta_conv1d_fwd_npu`) and recurrence
(`gated_delta_recurrence_fwd_npu`) with the graph's elementwise ops modeled
on the host in fp16, as the model's GDN layer builds them: silu,
`exp(-exp(A_log) * softplus(a + dt_bias))` with softplus linear above 10,
`sigmoid(b)`, and the per-head RMS norm times the weight, gated by
`sigmoid(z)`. Cases: the TP=8 shard (2 key and 6 value heads) at batch 1, 4
and 8, and the TP=1 layer (16 and 48) at batch 1 and 8, each sequence on
scattered rows of both pools, the conv and recurrent rows differing.
Checks:

- The output matches the chain to fp16 rounding of the chain's
  intermediates.
- The conv pool's new windows match exactly; the recurrent state to the
  same tolerance.
- Rows no sequence names are left untouched.
"""

from std.math import exp, log, sin, sqrt
from std.sys import exit
from max.gpu.host import DeviceBuffer, DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.target import npu_core_idx, npu_thread_idx

from builtin_kernels.qaic.qwen4_exp.hc_site import _x_slot
from builtin_kernels.qaic.qwen4_exp.vtcm_map import (
    HCB_DOWN_SLOT,
    WIN_SLOT,
    resident_slot,
)
from builtin_kernels.qaic.state_space import (
    gated_delta_conv1d_fwd_npu,
    gated_delta_decode_core_npu,
    gated_delta_recurrence_fwd_npu,
)
from builtin_kernels.qaic.state_space.decode_core import (
    _col_plan,
    _stage_conv_cols,
    _stage_gated_norm_rows,
    _stage_load_cols,
    _stage_prep_cols,
    _stage_recurrence_cols,
    _stage_store_cols,
    _stage_store_windows_cols,
)
from builtin_kernels.qaic.state_space.decode_core2 import (
    _col_plan2,
    _prefetch_cols2,
    _stage_conv_cols2,
    _stage_load_cols2,
    _stage_prep_cols2,
    _stage_recurrence_cols2,
    _stage_store_cols2,
    _stage_store_state_cols2,
)
from builtin_kernels.qaic.state_space.deferred_state import NoRegionMap
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES, global_barrier
from qaic_max.dma import DMAOps

comptime KD = 128
comptime VD = 128
comptime K = 4
comptime EPS: Float32 = 1e-6

comptime OUT_TOL = 1e-2
"""The error allowed relative to the largest output: the chain rounds the
conv output, the gates and the recurrence output to fp16 between ops."""
comptime STATE_TOL = 5e-3


def _wave(i: Int, scale: Float64) -> Float64:
    return sin(Float64(i + 1) * scale)


def _h(x: Float64) -> Float64:
    """Rounds to fp16, as a graph op on fp16 tensors does."""
    return x.cast[DType.float16]().cast[DType.float64]()


def _sigmoid(x: Float64) -> Float64:
    return 1.0 / (1.0 + exp(-x))


def _upload[
    dtype: DType
](
    ctx: DeviceContext, host: ImmPointer[Scalar[dtype], _], n: Int
) raises -> DeviceBuffer[dtype]:
    var buf = ctx.enqueue_create_buffer[dtype](n)
    ctx.enqueue_copy(buf, host)
    return buf^


def _cols_kernel[
    core2: Bool
](
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    rec_out: Pointer[Float32, MutUnsafeAnyOrigin],
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    z: Pointer[Float16, MutUnsafeAnyOrigin],
    a: Pointer[Float16, MutUnsafeAnyOrigin],
    b: Pointer[Float16, MutUnsafeAnyOrigin],
    conv_w: Pointer[Float16, MutUnsafeAnyOrigin],
    dt_bias: Pointer[Float16, MutUnsafeAnyOrigin],
    a_log: Pointer[Float16, MutUnsafeAnyOrigin],
    norm_w: Pointer[Float16, MutUnsafeAnyOrigin],
    conv_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    conv_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    rec_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    rec_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    nv: Int,
    nk: Int,
    eps: Float32,
):
    """The layer kernel's T4 sequence on its own: the column-split core of
    `decode_core` (`core2` False) or the G2 core, the barrier between the
    store and the window / state stores."""
    comptime cores = DRAGONFLY_NUM_CORES
    comptime if core2:
        var base = resident_slot[UInt8, HCB_DOWN_SLOT]()
        var plan = _col_plan2[KD, VD, cores](batch, nv, nk, base)
        var conv_map = NoRegionMap()
        var rec_map = NoRegionMap()
        _prefetch_cols2[KD, VD](
            plan,
            base,
            conv_w,
            conv_pool,
            conv_rows,
            rec_pool,
            rec_rows,
            row_offsets,
            dt_bias,
            a_log,
            conv_map,
            rec_map,
        )
        _stage_load_cols2[KD, VD](
            plan, base, qkv, a, b, row_offsets, conv_map, rec_map
        )
        _stage_conv_cols2[KD, VD](plan, base)
        _stage_prep_cols2[KD, VD](plan)
        _stage_recurrence_cols2[KD, VD](plan, base)
        _stage_store_cols2[KD, VD](plan, rec_out, row_offsets)
        global_barrier[cores]()
        _stage_store_state_cols2[KD, VD](
            plan, conv_pool, conv_rows, rec_pool, rec_rows, conv_map, rec_map
        )
    else:
        var plan = _col_plan[KD, VD, cores](
            batch, nv, nk, resident_slot[Float32, WIN_SLOT]()
        )
        _stage_load_cols[KD, VD](
            plan,
            qkv,
            conv_w,
            conv_pool,
            conv_rows,
            rec_pool,
            rec_rows,
            row_offsets,
        )
        _stage_conv_cols[KD, VD](plan, a, b, dt_bias, a_log, row_offsets)
        _stage_prep_cols[KD, VD](plan, conv_pool, conv_rows)
        _stage_recurrence_cols[KD, VD](plan)
        _stage_store_cols[KD, VD](
            plan, rec_out, rec_pool, rec_rows, row_offsets
        )
        global_barrier[cores]()
        _stage_store_windows_cols[KD, VD](plan, conv_pool, conv_rows)
    var xs = _x_slot()
    _stage_gated_norm_rows[VD](xs, rec_out, z, norm_w, batch * nv, eps)
    if Int(npu_core_idx()) == 0 and Int(npu_thread_idx()) == 0:
        _ = DMAOps.wait(
            DMAOps.submit_linear(
                UInt32(0),
                xs.unsafe_bitcast[UInt8](),
                UInt32(batch * nv * VD * 2),
                output.unsafe_bitcast[UInt8](),
                True,
                0,
            )
        )


def _launch_cols[
    core2: Bool
](
    ctx: DeviceContext,
    output: DeviceBuffer[.float16],
    qkv: DeviceBuffer[.float16],
    z: DeviceBuffer[.float16],
    a: DeviceBuffer[.float16],
    b: DeviceBuffer[.float16],
    w: DeviceBuffer[.float16],
    dt: DeviceBuffer[.float16],
    alog: DeviceBuffer[.float16],
    normw: DeviceBuffer[.float16],
    conv: DeviceBuffer[.float32],
    conv_rows: DeviceBuffer[.uint32],
    state: DeviceBuffer[.float32],
    rec_rows: DeviceBuffer[.uint32],
    roff: DeviceBuffer[.uint32],
    batch: Int,
    nv: Int,
    nk: Int,
) raises:
    var rec = ctx.enqueue_create_buffer[.float32](batch * nv * VD)
    var compiled = ctx.compile_function[_cols_kernel[core2]]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
        compiled,
        output.unsafe_ptr().as_unsafe_any_origin(),
        rec.unsafe_ptr().as_unsafe_any_origin(),
        qkv.unsafe_ptr().as_unsafe_any_origin(),
        z.unsafe_ptr().as_unsafe_any_origin(),
        a.unsafe_ptr().as_unsafe_any_origin(),
        b.unsafe_ptr().as_unsafe_any_origin(),
        w.unsafe_ptr().as_unsafe_any_origin(),
        dt.unsafe_ptr().as_unsafe_any_origin(),
        alog.unsafe_ptr().as_unsafe_any_origin(),
        normw.unsafe_ptr().as_unsafe_any_origin(),
        conv.unsafe_ptr().as_unsafe_any_origin(),
        conv_rows.unsafe_ptr().as_unsafe_any_origin(),
        state.unsafe_ptr().as_unsafe_any_origin(),
        rec_rows.unsafe_ptr().as_unsafe_any_origin(),
        roff.unsafe_ptr().as_unsafe_any_origin(),
        batch,
        nv,
        nk,
        EPS,
    )
    ctx.synchronize()
    _ = rec^


def _run_case(
    ctx: DeviceContext,
    name: String,
    nk: Int,
    nv: Int,
    batch: Int,
    rows: Int,
    arm: Int = 0,
) raises -> Bool:
    var key_dim = nk * KD
    var value_dim = nv * VD
    var conv_dim = 2 * key_dim + value_dim
    var tile = KD * VD
    var conv_elems = rows * conv_dim * (K - 1)
    var state_elems = rows * nv * tile

    var qkv = List(
        length=batch * conv_dim,
        fill_with=lambda (i: Int) -> Float16: Float16(0.8 * _wave(i, 0.0371)),
    )
    var z = List(
        length=batch * value_dim,
        fill_with=lambda (i: Int) -> Float16: Float16(2.0 * _wave(i, 0.0213)),
    )
    # Some `a + dt_bias` above 10, on softplus's linear branch.
    var a = List(
        length=batch * nv,
        fill_with=lambda (i: Int) -> Float16: Float16(
            11.0 if i % 7 == 3 else 4.0 * _wave(i, 0.731)
        ),
    )
    var b = List(
        length=batch * nv,
        fill_with=lambda (i: Int) -> Float16: Float16(3.0 * _wave(i, 0.317)),
    )
    var w = List(
        length=conv_dim * K,
        fill_with=lambda (i: Int) -> Float16: Float16(0.5 * _wave(i, 0.0917)),
    )
    var dt_bias = List(
        length=nv,
        fill_with=lambda (h: Int) -> Float16: Float16(_wave(h, 1.37)),
    )
    var a_log = List(
        length=nv,
        fill_with=lambda (h: Int) -> Float16: Float16(
            1.3 + 1.2 * _wave(h, 0.53)
        ),
    )
    var norm_w = List(
        length=VD,
        fill_with=lambda (i: Int) -> Float16: Float16(
            1.0 + 0.2 * _wave(i, 0.11)
        ),
    )
    var conv_in = List(
        length=conv_elems,
        fill_with=lambda (i: Int) -> Float32: Float32(0.5 * _wave(i, 0.0593)),
    )
    var state_in = List(
        length=state_elems,
        fill_with=lambda (i: Int) -> Float32: Float32(0.1 * _wave(i, 0.0137)),
    )
    var conv_rows = List(
        length=batch,
        fill_with=lambda (s: Int) {rows} -> UInt32: UInt32((s * 5 + 3) % rows),
    )
    var rec_rows = List(
        length=batch,
        fill_with=lambda (s: Int) {rows} -> UInt32: UInt32((s * 7 + 2) % rows),
    )
    var roff = List(
        length=batch + 1, fill_with=lambda (s: Int) -> UInt32: UInt32(s)
    )

    var qkv_d = _upload(ctx, qkv.unsafe_ptr(), batch * conv_dim)
    var z_d = _upload(ctx, z.unsafe_ptr(), batch * value_dim)
    var a_d = _upload(ctx, a.unsafe_ptr(), batch * nv)
    var b_d = _upload(ctx, b.unsafe_ptr(), batch * nv)
    var w_d = _upload(ctx, w.unsafe_ptr(), conv_dim * K)
    var dt_d = _upload(ctx, dt_bias.unsafe_ptr(), nv)
    var alog_d = _upload(ctx, a_log.unsafe_ptr(), nv)
    var normw_d = _upload(ctx, norm_w.unsafe_ptr(), VD)
    var conv_rows_d = _upload(ctx, conv_rows.unsafe_ptr(), batch)
    var rec_rows_d = _upload(ctx, rec_rows.unsafe_ptr(), batch)
    var roff_d = _upload(ctx, roff.unsafe_ptr(), batch + 1)

    # The fused step.
    var fused_conv_d = _upload(ctx, conv_in.unsafe_ptr(), conv_elems)
    var fused_state_d = _upload(ctx, state_in.unsafe_ptr(), state_elems)
    var fused_out_d = ctx.enqueue_create_buffer[.float16](batch * value_dim)
    if arm == 0:
        gated_delta_decode_core_npu[KD, VD](
            fused_out_d.unsafe_ptr().as_unsafe_any_origin(),
            qkv_d.unsafe_ptr().as_unsafe_any_origin(),
            z_d.unsafe_ptr().as_unsafe_any_origin(),
            a_d.unsafe_ptr().as_unsafe_any_origin(),
            b_d.unsafe_ptr().as_unsafe_any_origin(),
            w_d.unsafe_ptr().as_unsafe_any_origin(),
            dt_d.unsafe_ptr().as_unsafe_any_origin(),
            alog_d.unsafe_ptr().as_unsafe_any_origin(),
            normw_d.unsafe_ptr().as_unsafe_any_origin(),
            fused_conv_d.unsafe_ptr().as_unsafe_any_origin(),
            conv_rows_d.unsafe_ptr().as_unsafe_any_origin(),
            fused_state_d.unsafe_ptr().as_unsafe_any_origin(),
            rec_rows_d.unsafe_ptr().as_unsafe_any_origin(),
            roff_d.unsafe_ptr().as_unsafe_any_origin(),
            batch,
            nv,
            nk,
            EPS,
            ctx,
        )
    elif arm == 1:
        _launch_cols[False](
            ctx,
            fused_out_d,
            qkv_d,
            z_d,
            a_d,
            b_d,
            w_d,
            dt_d,
            alog_d,
            normw_d,
            fused_conv_d,
            conv_rows_d,
            fused_state_d,
            rec_rows_d,
            roff_d,
            batch,
            nv,
            nk,
        )
    else:
        _launch_cols[True](
            ctx,
            fused_out_d,
            qkv_d,
            z_d,
            a_d,
            b_d,
            w_d,
            dt_d,
            alog_d,
            normw_d,
            fused_conv_d,
            conv_rows_d,
            fused_state_d,
            rec_rows_d,
            roff_d,
            batch,
            nv,
            nk,
        )
    var fused_out = List(length=batch * value_dim, fill=Float16(0))
    var fused_conv = List(length=conv_elems, fill=Float32(0))
    var fused_state = List(length=state_elems, fill=Float32(0))
    ctx.enqueue_copy(fused_out, fused_out_d)
    ctx.enqueue_copy(fused_conv, fused_conv_d)
    ctx.enqueue_copy(fused_state, fused_state_d)
    ctx.synchronize()

    # The chain: device conv, host silu and gates, device recurrence, host
    # norm and gate.
    var conv_d = _upload(ctx, conv_in.unsafe_ptr(), conv_elems)
    var state_d = _upload(ctx, state_in.unsafe_ptr(), state_elems)
    var conv_out_d = ctx.enqueue_create_buffer[.float16](batch * conv_dim)
    gated_delta_conv1d_fwd_npu[KERNEL_SIZE=K](
        conv_out_d.unsafe_ptr().as_unsafe_any_origin(),
        qkv_d.unsafe_ptr().as_unsafe_any_origin(),
        w_d.unsafe_ptr().as_unsafe_any_origin(),
        conv_d.unsafe_ptr().as_unsafe_any_origin(),
        conv_rows_d.unsafe_ptr().as_unsafe_any_origin(),
        roff_d.unsafe_ptr().as_unsafe_any_origin(),
        batch,
        conv_dim,
        ctx,
    )
    var conv_out = List(length=batch * conv_dim, fill=Float16(0))
    ctx.enqueue_copy(conv_out, conv_out_d)
    ctx.synchronize()
    for i in range(batch * conv_dim):
        var c = Float64(conv_out[i])
        conv_out[i] = Float16(_h(c * _sigmoid(c)))
    var decay = List(length=batch * nv, fill=Float16(0))
    var beta = List(length=batch * nv, fill=Float16(0))
    for s in range(batch):
        for h in range(nv):
            var i = s * nv + h
            var x = _h(Float64(a[i]) + Float64(dt_bias[h]))
            var softplus = x if x > 10.0 else _h(log(_h(1.0 + _h(exp(x)))))
            var rate = _h(exp(Float64(a_log[h])))
            decay[i] = Float16(_h(exp(-_h(rate * softplus))))
            beta[i] = Float16(_h(_sigmoid(Float64(b[i]))))
    var silu_d = _upload(ctx, conv_out.unsafe_ptr(), batch * conv_dim)
    var decay_d = _upload(ctx, decay.unsafe_ptr(), batch * nv)
    var beta_d = _upload(ctx, beta.unsafe_ptr(), batch * nv)
    var rec_d = ctx.enqueue_create_buffer[.float16](batch * value_dim)
    gated_delta_recurrence_fwd_npu[KEY_HEAD_DIM=KD, VALUE_HEAD_DIM=VD](
        rec_d.unsafe_ptr().as_unsafe_any_origin(),
        silu_d.unsafe_ptr().as_unsafe_any_origin(),
        decay_d.unsafe_ptr().as_unsafe_any_origin(),
        beta_d.unsafe_ptr().as_unsafe_any_origin(),
        state_d.unsafe_ptr().as_unsafe_any_origin(),
        rec_rows_d.unsafe_ptr().as_unsafe_any_origin(),
        roff_d.unsafe_ptr().as_unsafe_any_origin(),
        batch,
        nv,
        nk,
        key_dim,
        conv_dim,
        ctx,
    )
    var rec = List(length=batch * value_dim, fill=Float16(0))
    var chain_conv = List(length=conv_elems, fill=Float32(0))
    var chain_state = List(length=state_elems, fill=Float32(0))
    ctx.enqueue_copy(rec, rec_d)
    ctx.enqueue_copy(chain_conv, conv_d)
    ctx.enqueue_copy(chain_state, state_d)
    ctx.synchronize()

    var want = List[Float64](length=batch * value_dim, fill=0.0)
    for s in range(batch):
        for h in range(nv):
            var base = s * value_dim + h * VD
            var sum_sq = 0.0
            for c in range(VD):
                var y = Float64(rec[base + c])
                sum_sq += y * y
            var inv_rms = 1.0 / sqrt(sum_sq / Float64(VD) + Float64(EPS))
            for c in range(VD):
                var normed = _h(
                    _h(Float64(rec[base + c]) * inv_rms) * Float64(norm_w[c])
                )
                var gate = _h(_sigmoid(Float64(z[base + c])))
                want[base + c] = _h(normed * gate)

    var errors = 0
    var out_scale = 1e-3
    for i in range(batch * value_dim):
        out_scale = max(out_scale, abs(want[i]))
    var worst_out = 0.0
    for i in range(batch * value_dim):
        var err = abs(Float64(fused_out[i]) - want[i])
        worst_out = max(worst_out, err)
        if err > OUT_TOL * out_scale:
            if errors < 8:
                print(
                    "  out mismatch i=",
                    i,
                    "got=",
                    fused_out[i],
                    "want=",
                    want[i],
                )
            errors += 1

    var conv_used = List[Bool](length=rows, fill=False)
    var rec_used = List[Bool](length=rows, fill=False)
    for s in range(batch):
        conv_used[Int(conv_rows[s])] = True
        rec_used[Int(rec_rows[s])] = True
    var row_conv = conv_dim * (K - 1)
    for i in range(conv_elems):
        var want_c = chain_conv[i] if conv_used[i // row_conv] else conv_in[i]
        if fused_conv[i] != want_c:
            if errors < 8:
                print(
                    "  conv pool mismatch i=",
                    i,
                    "got=",
                    fused_conv[i],
                    "want=",
                    want_c,
                )
            errors += 1
    var state_scale = 1e-3
    for i in range(state_elems):
        state_scale = max(state_scale, abs(Float64(chain_state[i])))
    var worst_state = 0.0
    var row_state = nv * tile
    for i in range(state_elems):
        var got = Float64(fused_state[i])
        if not rec_used[i // row_state]:
            if fused_state[i] != state_in[i]:
                if errors < 8:
                    print("  unused state row written at", i)
                errors += 1
            continue
        var err = abs(got - Float64(chain_state[i]))
        worst_state = max(worst_state, err)
        if err > STATE_TOL * state_scale:
            if errors < 8:
                print(
                    "  state mismatch i=",
                    i,
                    "got=",
                    got,
                    "want=",
                    chain_state[i],
                )
            errors += 1

    var ok = errors == 0
    print(
        "  ",
        name,
        "PASS" if ok else "FAIL",
        "errors=",
        errors,
        "out_err=",
        worst_out / out_scale,
        "state_err=",
        worst_state / state_scale,
    )

    # The kernels reach the device buffers through pointers that don't keep
    # them alive, and the host lists' last use is an async copy; keep them all
    # alive past the sync.
    _ = qkv_d^
    _ = z_d^
    _ = a_d^
    _ = b_d^
    _ = w_d^
    _ = dt_d^
    _ = alog_d^
    _ = normw_d^
    _ = conv_rows_d^
    _ = rec_rows_d^
    _ = roff_d^
    _ = fused_conv_d^
    _ = fused_state_d^
    _ = fused_out_d^
    _ = conv_d^
    _ = state_d^
    _ = conv_out_d^
    _ = silu_d^
    _ = decay_d^
    _ = beta_d^
    _ = rec_d^
    _ = qkv^
    _ = w^
    _ = roff^
    _ = conv_out^
    _ = decay^
    _ = beta^
    return ok


def main() raises:
    print("== test_gated_delta_decode_core ==")
    var ok = True
    with DeviceContext.qaic() as ctx:
        ok &= _run_case(ctx, "tp8 batch 1", 2, 6, 1, 3)
        ok &= _run_case(ctx, "tp8 batch 4", 2, 6, 4, 11)
        ok &= _run_case(ctx, "tp8 batch 8", 2, 6, 8, 13)
        ok &= _run_case(ctx, "tp1 batch 1", 16, 48, 1, 2)
        ok &= _run_case(ctx, "tp1 batch 8", 16, 48, 8, 9)
        # The column-split T4 core (the layer kernel's) and the G2 core: the
        # TP=8 shard only (the G2 state prefetch region is sized for it).
        # Pool rows 6 at batch 2: rows 5 would give both sequences conv row 3.
        for arm in range(1, 3):
            var tag = String("cols " if arm == 1 else "core2 ")
            ok &= _run_case(ctx, tag + "tp8 batch 1", 2, 6, 1, 3, arm)
            ok &= _run_case(ctx, tag + "tp8 batch 2", 2, 6, 2, 6, arm)
            ok &= _run_case(ctx, tag + "tp8 batch 4", 2, 6, 4, 11, arm)
            ok &= _run_case(ctx, tag + "tp8 batch 8", 2, 6, 8, 13, arm)
    if not ok:
        print("FAIL")
        exit(1)
    print("PASS")
