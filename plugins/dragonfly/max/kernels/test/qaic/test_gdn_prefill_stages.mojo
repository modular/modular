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
"""Host-reference test of three Qwen3.8 GDN prefill stage bodies.

`gdn_gated_norm_body` (per head `x / rms(x) * weight * sigmoid(z)`) runs at
token counts that do not divide across the workers, below the worker count,
with a partial last block, with four or more blocks per worker (the third
value buffer and its store wait), and at a width whose row limits the block
size.
`_gdn_prefill_gates_stage` (silu, decay, beta) runs with slot counts that are
not a multiple of 64, head counts that do not divide 64, and both buffering
arms; `pipe=True` reaches its second and third block per worker (prefetch,
buffer-set toggle, store waits) at rows above `WORKERS * _GATE_BLOCK_ROWS`.
`gdn_chunk_shared_body` (key-head kn, qn and the chunk dot products) runs on
sequences whose lengths are not multiples of 16, with empty sequences, with
units below and above the worker count, and with rows below `rows_cap`.
`gdn_chunk_body` has no host reference here and is not covered.
"""

from std.math import exp, inf, log, sin, sqrt
from std.sys import exit
from max.gpu.host import DeviceBuffer, DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.qwen4_exp.gdn_prefill_stages import (
    _GATE_BLOCK_ROWS,
    _NORM_BLOCK_ROWS,
    _gdn_prefill_gates_stage,
    gdn_gated_norm_body,
)
from builtin_kernels.qaic.glm53.common import NUM_COMPUTE_THREADS
from builtin_kernels.qaic.glm53.kda_chunk import CHUNK, HEAD_DIM, HVX_WORKERS
from builtin_kernels.qaic.state_space.gdn_chunk import (
    gdn_chunk_shared_kernel,
    gdn_chunk_shared_layout,
)
from builtin_kernels.qaic.state_space.recurrence import RECURRENCE_EPS
from qaic_max.dma import UINT16_MAX_U32
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime WORKERS = DRAGONFLY_NUM_CORES * NUM_COMPUTE_THREADS
"""Workers of both stages: one per compute thread of every core."""
comptime EPS: Float32 = 1e-6
comptime NORM_TOL = 1e-2
"""The error allowed relative to the largest reference output."""
comptime GATE_TOL = 5e-3
"""The error allowed on decay and beta, both in [0, 1]."""
comptime SHARED_WORKERS = DRAGONFLY_NUM_CORES * HVX_WORKERS
"""Workers of `gdn_chunk_shared_body`: one per HVX thread of every core."""
comptime KN_TOL = 1e-5
"""Bound on kn and qn: fp32 of fp16 inputs, error ~1e-6 of the largest."""
comptime DOT_TOL = 1e-4
"""Dots: fp32 sums of 128 products in a tree order, so a looser bound."""
comptime SENTINEL: Float32 = 7.0
"""Prefill of the scratch: rows past the live ones must keep it."""


def _err(want: Float64, got: Float64) -> Float64:
    # NaN-safe: std max drops NaN, so a non-finite output must read as +inf.
    if got - got != 0.0:
        return inf[DType.float64]()
    return abs(want - got)


def _wave(i: Int, scale: Float64) -> Float64:
    return sin(Float64(i + 1) * scale)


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


def _norm_kernel(
    values: Pointer[Float16, MutUnsafeAnyOrigin],
    gate: Pointer[Float16, MutUnsafeAnyOrigin],
    weight: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    tokens: Int,
    num_heads: Int,
    head_dim: Int,
    epsilon: Float32,
):
    gdn_gated_norm_body[DRAGONFLY_NUM_CORES](
        values, gate, weight, output, tokens, num_heads, head_dim, epsilon
    )


def _gates_kernel[
    pipe: Bool
](
    conv_out: Pointer[Float16, MutUnsafeAnyOrigin],
    decay: Pointer[Float16, MutUnsafeAnyOrigin],
    beta: Pointer[Float16, MutUnsafeAnyOrigin],
    a: Pointer[Float16, MutUnsafeAnyOrigin],
    b: Pointer[Float16, MutUnsafeAnyOrigin],
    dt_bias: Pointer[Float16, MutUnsafeAnyOrigin],
    a_log: Pointer[Float16, MutUnsafeAnyOrigin],
    rows: Int,
    conv_dim: Int,
    nv: Int,
):
    _gdn_prefill_gates_stage[DRAGONFLY_NUM_CORES](
        conv_out, decay, beta, a, b, dt_bias, a_log, rows, conv_dim, nv, pipe
    )


def _norm_case(
    ctx: DeviceContext, tokens: Int, num_heads: Int, head_dim: Int
) raises -> Bool:
    var width = num_heads * head_dim
    var values = List(
        length=tokens * width,
        fill_with=lambda (i: Int) -> Float16: Float16(2.0 * _wave(i, 0.0371)),
    )
    var gate = List(
        length=tokens * width,
        fill_with=lambda (i: Int) -> Float16: Float16(3.0 * _wave(i, 0.0213)),
    )
    var weight = List(
        length=head_dim,
        fill_with=lambda (i: Int) -> Float16: Float16(
            1.0 + 0.2 * _wave(i, 0.11)
        ),
    )
    var out = List(length=tokens * width, fill=Float16(0))
    var values_d = _upload(ctx, values.unsafe_ptr(), tokens * width)
    var gate_d = _upload(ctx, gate.unsafe_ptr(), tokens * width)
    var weight_d = _upload(ctx, weight.unsafe_ptr(), head_dim)
    var out_d = ctx.enqueue_create_buffer[.float16](tokens * width)
    ctx.enqueue_copy(out_d, out.unsafe_ptr())
    var compiled = ctx.compile_function[_norm_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
        compiled,
        values_d.unsafe_ptr().as_unsafe_any_origin(),
        gate_d.unsafe_ptr().as_unsafe_any_origin(),
        weight_d.unsafe_ptr().as_unsafe_any_origin(),
        out_d.unsafe_ptr().as_unsafe_any_origin(),
        tokens,
        num_heads,
        head_dim,
        EPS,
    )
    ctx.enqueue_copy(out, out_d)
    ctx.synchronize()

    var worst = Float64(0)
    var scale = Float64(0)
    for t in range(tokens):
        for h in range(num_heads):
            var at = t * width + h * head_dim
            var sum_sq = Float64(0)
            for c in range(head_dim):
                var x = Float64(values[at + c])
                sum_sq += x * x
            var inv = 1.0 / sqrt(sum_sq / Float64(head_dim) + Float64(EPS))
            for c in range(head_dim):
                var want = (
                    Float64(values[at + c])
                    * inv
                    * Float64(weight[c])
                    * _sigmoid(Float64(gate[at + c]))
                )
                scale = max(scale, abs(want))
                worst = max(worst, _err(want, Float64(out[at + c])))
    var ok = worst <= NORM_TOL * scale
    print(
        "norm tokens=",
        tokens,
        "heads=",
        num_heads,
        "err=",
        worst / scale,
        "PASS" if ok else "FAIL",
    )
    _ = values_d^
    _ = gate_d^
    _ = weight_d^
    _ = out_d^
    _ = values^
    _ = gate^
    _ = weight^
    return ok


def _gates_case[
    pipe: Bool
](ctx: DeviceContext, rows: Int, nv: Int) raises -> Bool:
    var conv_dim = 128
    var conv = List(
        length=rows * conv_dim,
        fill_with=lambda (i: Int) -> Float16: Float16(3.0 * _wave(i, 0.0371)),
    )
    # Some `a + dt_bias` above 10, on softplus's linear branch.
    var a = List(
        length=rows * nv,
        fill_with=lambda (i: Int) -> Float16: Float16(
            11.0 if i % 7 == 3 else 4.0 * _wave(i, 0.731)
        ),
    )
    var b = List(
        length=rows * nv,
        fill_with=lambda (i: Int) -> Float16: Float16(3.0 * _wave(i, 0.317)),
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
    var decay = List(length=rows * nv, fill=Float16(0))
    var beta = List(length=rows * nv, fill=Float16(0))
    var conv_out = List(length=rows * conv_dim, fill=Float16(0))
    var conv_d = _upload(ctx, conv.unsafe_ptr(), rows * conv_dim)
    var a_d = _upload(ctx, a.unsafe_ptr(), rows * nv)
    var b_d = _upload(ctx, b.unsafe_ptr(), rows * nv)
    var dt_d = _upload(ctx, dt_bias.unsafe_ptr(), nv)
    var alog_d = _upload(ctx, a_log.unsafe_ptr(), nv)
    var decay_d = ctx.enqueue_create_buffer[.float16](rows * nv)
    var beta_d = ctx.enqueue_create_buffer[.float16](rows * nv)
    ctx.enqueue_copy(decay_d, decay.unsafe_ptr())
    ctx.enqueue_copy(beta_d, beta.unsafe_ptr())
    var compiled = ctx.compile_function[_gates_kernel[pipe]]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
        compiled,
        conv_d.unsafe_ptr().as_unsafe_any_origin(),
        decay_d.unsafe_ptr().as_unsafe_any_origin(),
        beta_d.unsafe_ptr().as_unsafe_any_origin(),
        a_d.unsafe_ptr().as_unsafe_any_origin(),
        b_d.unsafe_ptr().as_unsafe_any_origin(),
        dt_d.unsafe_ptr().as_unsafe_any_origin(),
        alog_d.unsafe_ptr().as_unsafe_any_origin(),
        rows,
        conv_dim,
        nv,
    )
    ctx.enqueue_copy(decay, decay_d)
    ctx.enqueue_copy(beta, beta_d)
    ctx.enqueue_copy(conv_out, conv_d)
    ctx.synchronize()

    var worst = Float64(0)
    var worst_silu = Float64(0)
    var silu_scale = Float64(0)
    for t in range(rows):
        for h in range(nv):
            var x = Float64(a[t * nv + h]) + Float64(dt_bias[h])
            var softplus = x if x > 10.0 else log(1.0 + exp(x))
            var d = exp(-exp(Float64(a_log[h])) * softplus)
            var g = _sigmoid(Float64(b[t * nv + h]))
            worst = max(worst, _err(d, Float64(decay[t * nv + h])))
            worst = max(worst, _err(g, Float64(beta[t * nv + h])))
    for i in range(rows * conv_dim):
        var x = Float64(conv[i])
        var want = x * _sigmoid(x)
        silu_scale = max(silu_scale, abs(want))
        worst_silu = max(worst_silu, _err(want, Float64(conv_out[i])))
    var ok = worst <= GATE_TOL and worst_silu <= NORM_TOL * silu_scale
    print(
        "gates pipe=",
        pipe,
        "rows=",
        rows,
        "nv=",
        nv,
        "gate_err=",
        worst,
        "silu_err=",
        worst_silu / silu_scale,
        "PASS" if ok else "FAIL",
    )
    _ = conv_d^
    _ = a_d^
    _ = b_d^
    _ = dt_d^
    _ = alog_d^
    _ = decay_d^
    _ = beta_d^
    _ = conv^
    _ = a^
    _ = b^
    return ok


def _shared_case(
    ctx: DeviceContext, lens: List[Int], nk: Int, rows_cap: Int
) raises -> Bool:
    var batch = len(lens)
    var offsets = List[UInt32](length=batch + 1, fill=UInt32(0))
    for b in range(batch):
        offsets[b + 1] = offsets[b] + UInt32(lens[b])
    var total = Int(offsets[batch])
    var units = 0
    for b in range(batch):
        units += nk * ((lens[b] + CHUNK - 1) // CHUNK)
    var key_dim = nk * HEAD_DIM
    var conv_dim = 2 * key_dim + 256
    var layout = gdn_chunk_shared_layout(rows_cap, nk)
    var qkv = List(
        length=rows_cap * conv_dim,
        fill_with=lambda (i: Int) -> Float16: Float16(2.0 * _wave(i, 0.0371)),
    )
    var kn = List(length=layout[0], fill=SENTINEL)
    var qn = List(length=layout[1], fill=SENTINEL)
    var dots = List(length=layout[2], fill=SENTINEL)
    var qkv_d = _upload(ctx, qkv.unsafe_ptr(), rows_cap * conv_dim)
    var kn_d = _upload(ctx, kn.unsafe_ptr(), layout[0])
    var qn_d = _upload(ctx, qn.unsafe_ptr(), layout[1])
    var dots_d = _upload(ctx, dots.unsafe_ptr(), layout[2])
    var offsets_d = _upload(ctx, offsets.unsafe_ptr(), batch + 1)
    # As `_gdn_chunk_launch` launches the shared stage: all cores, no mask.
    comptime shared_func = gdn_chunk_shared_kernel[DRAGONFLY_NUM_CORES]
    var compiled = ctx.compile_function[shared_func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
        compiled,
        qkv_d.unsafe_ptr().as_unsafe_any_origin(),
        kn_d.unsafe_ptr().as_unsafe_any_origin(),
        qn_d.unsafe_ptr().as_unsafe_any_origin(),
        dots_d.unsafe_ptr().as_unsafe_any_origin(),
        offsets_d.unsafe_ptr().as_unsafe_any_origin(),
        batch,
        nk,
        key_dim,
        conv_dim,
        rows_cap,
    )
    ctx.enqueue_copy(kn, kn_d)
    ctx.enqueue_copy(qn, qn_d)
    ctx.enqueue_copy(dots, dots_d)
    ctx.synchronize()

    # gdn_chunk_shared_body: kn, qn = k, q / sqrt(sum^2 + eps) per row; rows
    # go in 16-row chunks, and row i's 32 dots are qn_i . kn_j (lanes 0-15)
    # and kn_i . kn_j (lanes 16-31) for chunk rows j <= i, else 0.
    var want_kn = List(length=layout[0], fill=Float64(SENTINEL))
    var want_qn = List(length=layout[1], fill=Float64(SENTINEL))
    var want_dots = List(length=layout[2], fill=Float64(SENTINEL))
    for kh in range(nk):
        for b in range(batch):
            var start = Int(offsets[b])
            var end = Int(offsets[b + 1])
            for t in range(start, end):
                var at = kh * rows_cap + t
                var q_at = t * conv_dim + kh * HEAD_DIM
                var k_at = q_at + key_dim
                var k_sq = Float64(0)
                var q_sq = Float64(0)
                for c in range(HEAD_DIM):
                    k_sq += Float64(qkv[k_at + c]) * Float64(qkv[k_at + c])
                    q_sq += Float64(qkv[q_at + c]) * Float64(qkv[q_at + c])
                var k_inv = 1.0 / sqrt(k_sq + Float64(RECURRENCE_EPS))
                var q_inv = 1.0 / sqrt(q_sq + Float64(RECURRENCE_EPS))
                for c in range(HEAD_DIM):
                    want_kn[at * HEAD_DIM + c] = Float64(qkv[k_at + c]) * k_inv
                    want_qn[at * HEAD_DIM + c] = Float64(qkv[q_at + c]) * q_inv
            for t in range(start, end):
                var base = start + (t - start) // CHUNK * CHUNK
                for j in range(CHUNK):
                    var qk = Float64(0)
                    var kk = Float64(0)
                    if base + j <= t:
                        for c in range(HEAD_DIM):
                            var row_at = (kh * rows_cap + t) * HEAD_DIM + c
                            var kj = want_kn[
                                (kh * rows_cap + base + j) * HEAD_DIM + c
                            ]
                            qk += want_qn[row_at] * kj
                            kk += want_kn[row_at] * kj
                    want_dots[(kh * rows_cap + t) * 32 + j] = qk
                    want_dots[(kh * rows_cap + t) * 32 + CHUNK + j] = kk

    var kn_err = Float64(0)
    var qn_err = Float64(0)
    var dot_err = Float64(0)
    var kn_scale = Float64(0)
    var dot_scale = Float64(0)
    for i in range(layout[0]):
        if want_kn[i] != Float64(SENTINEL):
            kn_scale = max(kn_scale, abs(want_kn[i]), abs(want_qn[i]))
        kn_err = max(kn_err, _err(want_kn[i], Float64(kn[i])))
        qn_err = max(qn_err, _err(want_qn[i], Float64(qn[i])))
    for i in range(layout[2]):
        if want_dots[i] != Float64(SENTINEL):
            dot_scale = max(dot_scale, abs(want_dots[i]))
        dot_err = max(dot_err, _err(want_dots[i], Float64(dots[i])))
    var ok = (
        max(kn_err, qn_err) <= KN_TOL * kn_scale
        and dot_err <= DOT_TOL * dot_scale
    )
    print(
        "shared lens=",
        batch,
        "total=",
        total,
        "rows_cap=",
        rows_cap,
        "nk=",
        nk,
        "units=",
        units,
        "workers=",
        SHARED_WORKERS,
        "kn_err=",
        kn_err,
        "qn_err=",
        qn_err,
        "dot_err=",
        dot_err / dot_scale,
        "PASS" if ok else "FAIL",
    )
    _ = qkv_d^
    _ = kn_d^
    _ = qn_d^
    _ = dots_d^
    _ = offsets_d^
    _ = qkv^
    return ok


def main() raises:
    print("== test_gdn_prefill_stages ==")
    var ok = True
    with DeviceContext.qaic() as ctx:
        # Tokens: one, below the worker count, one block, a partial last
        # block, and many blocks. 32 heads makes a block row hit the limit.
        for tokens in [1, 3, 8, 13, 100, 517]:
            ok &= _norm_case(ctx, tokens, 6, 128)
        ok &= _norm_case(ctx, 2, 2, 128)
        ok &= _norm_case(ctx, 37, 32, 128)
        # Four full blocks per worker plus a partial one: every value buffer
        # is reloaded after its store, and the 32-head width clamps the block.
        ok &= _norm_case(ctx, WORKERS * _NORM_BLOCK_ROWS * 4 + 5, 6, 128)
        var clamp_rows = Int(UINT16_MAX_U32) // (32 * 128 * 2)
        ok &= _norm_case(ctx, WORKERS * clamp_rows * 4 + 3, 32, 128)
        # Rows: one (below the worker count), 10 (60 slots, not a multiple
        # of 64), one block, a partial last block and many blocks; heads 6
        # and 5 do not divide 64, 4 does. The last two counts give a worker
        # a second and a third block.
        comptime for pipe in [False, True]:
            for nv in [6, 5, 4]:
                for rows in [
                    1,
                    10,
                    64,
                    100,
                    777,
                    WORKERS * _GATE_BLOCK_ROWS + 10,
                    2 * WORKERS * _GATE_BLOCK_ROWS + 10,
                ]:
                    ok &= _gates_case[pipe](ctx, rows, nv)
        # Units: one (below the workers), a few lengths off 16 with an empty
        # sequence first, middle and last, rows_cap above the live rows, and
        # more units than workers with a start residue that rotates.
        ok &= _shared_case(ctx, [5], 1, 5)
        ok &= _shared_case(ctx, [0, 19], 2, 22)
        ok &= _shared_case(ctx, [37, 0, 16, 1, 90, 17, 0], 3, 175)
        ok &= _shared_case(ctx, [19, 0], 2, 19)
        var big: List[Int] = [16 * SHARED_WORKERS + 7, 33, 0, 50, 1, 129]
        ok &= _shared_case(ctx, big, 2, 16 * SHARED_WORKERS + 7 + 213 + 9)
    if not ok:
        print("FAIL")
        exit(1)
    print("PASS")
