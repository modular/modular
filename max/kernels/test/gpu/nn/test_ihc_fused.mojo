# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
# The fused iHC pre site (`nn.ihc_fused`) against a float64 model, with and
# without the previous site's write-back, with both gate bands and with `pre`
# alone, at no rows, one, a ragged 16-row tile, a decode step and a prefill
# chunk. Then batch invariance: the first 16 rows of a 1,024-row batch
# run alone (the decode cluster width) and with the batch (the prefill width),
# and must match bit for bit.
#
# The new streams must match the model bit for bit (one fused multiply-add,
# one rounding). The gates are held to 1e-5: the kernel keeps about 16 bits of
# the weight and sums in float32. The output is modeled from the kernel's own
# `pre` with its roundings (the collapse and the normalized value rounded to
# bfloat16 before gamma), to 2^-6 of the element, accepting either bfloat16
# neighbour where the collapse sits on a tie, as `test_ihc.mojo` does.

from std.math import exp, sqrt
from std.memory import bitcast
from std.testing import assert_true
from std.utils.numerics import isfinite, nan

from layout import Idx, TileTensor, row_major
from max.gpu.host import DeviceBuffer, DeviceContext
from nn.ihc_fused import IHC_FUSED_DECODE_ROWS, ihc_fused, ihc_fused_pre

comptime HC = 4
comptime MAGNITUDE = Float32(2.0)
comptime HC_EPS = Float32(1e-6)
comptime RMS_EPS = Float32(1e-5)
comptime NORM_EPS = Float32(1e-5)
comptime GATE_TOL = 1e-5
comptime SENTINEL = nan[DType.float32]()
"""Written to the outputs first, so a row the kernel skips shows."""


def _hashed(seed: Int, i: Int) -> Float64:
    """A hashed value in `[-0.5, 0.5)`."""
    var h = UInt64(seed) * 0x9E3779B97F4A7C15 + UInt64(i) * 0xBF58476D1CE4E5B9
    h ^= h >> 33
    h *= 0xFF51AFD7ED558CCD
    h ^= h >> 33
    return Float64(UInt32(h >> 40)) / Float64(1 << 24) - 0.5


def _sigmoid(x: Float64) -> Float64:
    return 1 / (1 + exp(-x))


def _bf16(x: Float64) -> Float64:
    return Float64(Scalar[DType.bfloat16](Float32(x)).cast[DType.float32]())


def run_case[
    hidden: Int,
    num_mix: Int,
    cluster: Int,
    write_back: Bool,
    dispatch: Bool = False,
](ctx: DeviceContext, rows: Int) raises -> Bool:
    """Runs one case; returns whether every element is within its bar."""
    comptime k = HC * hidden
    comptime bands = num_mix // HC
    var n = max(rows, 1)

    var streams_h = ctx.enqueue_create_host_buffer[DType.bfloat16](n * k)
    var y_h = ctx.enqueue_create_host_buffer[DType.bfloat16](n * hidden)
    # The previous site's `gates`: `pre` (junk here), then `post`.
    var post_h = ctx.enqueue_create_host_buffer[DType.float32](n * 2 * HC)
    var fn_h = ctx.enqueue_create_host_buffer[DType.float32](num_mix * k)
    var base_h = ctx.enqueue_create_host_buffer[DType.float32](num_mix)
    var scale_h = ctx.enqueue_create_host_buffer[DType.float32](bands)
    var gamma_h = ctx.enqueue_create_host_buffer[DType.bfloat16](hidden)
    # Uniform with unit variance; `fn` keeps the logits near one.
    for i in range(n * k):
        streams_h[i] = Scalar[DType.bfloat16](
            Float32(_hashed(rows + 1, i) * 3.4641)
        )
    for i in range(n * hidden):
        y_h[i] = Scalar[DType.bfloat16](Float32(_hashed(rows + 2, i) * 3.4641))
    for i in range(n * 2 * HC):
        post_h[i] = (
            7 if i % (2 * HC) < HC else Float32(1 + 2 * _hashed(rows + 3, i))
        )
    for i in range(num_mix * k):
        fn_h[i] = Float32(_hashed(7, i) * 3.4641 / sqrt(Float64(k)))
    for i in range(num_mix):
        base_h[i] = Float32(_hashed(8, i))
    for i in range(bands):
        scale_h[i] = Float32(0.6 + 0.3 * Float64(i))
    for i in range(hidden):
        gamma_h[i] = Scalar[DType.bfloat16](Float32(1 + 0.2 * _hashed(9, i)))

    var streams_d = ctx.enqueue_create_buffer[DType.bfloat16](n * k)
    var y_d = ctx.enqueue_create_buffer[DType.bfloat16](n * hidden)
    var post_d = ctx.enqueue_create_buffer[DType.float32](n * 2 * HC)
    var fn_d = ctx.enqueue_create_buffer[DType.float32](num_mix * k)
    var base_d = ctx.enqueue_create_buffer[DType.float32](num_mix)
    var scale_d = ctx.enqueue_create_buffer[DType.float32](bands)
    var gamma_d = ctx.enqueue_create_buffer[DType.bfloat16](hidden)
    var new_d = ctx.enqueue_create_buffer[DType.bfloat16](n * k)
    var gates_d = ctx.enqueue_create_buffer[DType.float32](n * num_mix)
    var out_d = ctx.enqueue_create_buffer[DType.bfloat16](n * hidden)
    ctx.enqueue_copy(streams_d, streams_h)
    ctx.enqueue_copy(y_d, y_h)
    ctx.enqueue_copy(post_d, post_h)
    ctx.enqueue_copy(fn_d, fn_h)
    ctx.enqueue_copy(base_d, base_h)
    ctx.enqueue_copy(scale_d, scale_h)
    ctx.enqueue_copy(gamma_d, gamma_h)
    new_d.enqueue_fill(SENTINEL.cast[DType.bfloat16]())
    gates_d.enqueue_fill(SENTINEL)
    out_d.enqueue_fill(SENTINEL.cast[DType.bfloat16]())

    var new_t = TileTensor(new_d, row_major((rows, Idx[HC], Idx[hidden])))
    var out_t = TileTensor(out_d, row_major((rows, Idx[hidden])))
    var gates_t = TileTensor(gates_d, row_major((rows, Idx[num_mix])))
    var streams_t = TileTensor(
        streams_d, row_major((rows, Idx[HC], Idx[hidden]))
    ).as_imm()
    var y_t = TileTensor(y_d, row_major((rows, Idx[hidden]))).as_imm()
    var post_t = TileTensor(post_d, row_major((rows, Idx[2 * HC]))).as_imm()
    var fn_t = TileTensor(fn_d, row_major((Idx[num_mix], Idx[k]))).as_imm()
    var base_t = TileTensor(base_d, row_major((Idx[num_mix],))).as_imm()
    var scale_t = TileTensor(scale_d, row_major((Idx[bands],))).as_imm()
    var gamma_t = TileTensor(gamma_d, row_major((Idx[hidden],))).as_imm()
    comptime if dispatch:
        ihc_fused_pre[hidden, num_mix, write_back](
            new_t,
            out_t,
            gates_t,
            streams_t,
            y_t,
            post_t,
            fn_t,
            base_t,
            scale_t,
            gamma_t,
            MAGNITUDE,
            HC_EPS,
            RMS_EPS,
            NORM_EPS,
            ctx,
        )
    else:
        ihc_fused[hidden, num_mix, cluster, write_back](
            new_t,
            out_t,
            gates_t,
            streams_t,
            y_t,
            post_t,
            fn_t,
            base_t,
            scale_t,
            gamma_t,
            MAGNITUDE,
            HC_EPS,
            RMS_EPS,
            NORM_EPS,
            ctx,
        )
    var new_h = ctx.enqueue_create_host_buffer[DType.bfloat16](n * k)
    var gates_o = ctx.enqueue_create_host_buffer[DType.float32](n * num_mix)
    var out_h = ctx.enqueue_create_host_buffer[DType.bfloat16](n * hidden)
    ctx.enqueue_copy(new_h, new_d)
    ctx.enqueue_copy(gates_o, gates_d)
    ctx.enqueue_copy(out_h, out_d)
    ctx.synchronize()

    var bad_streams = 0
    var bad_gates = 0
    var bad_out = 0
    var worst_gate = 0.0
    var model = List[Float64](length=k, fill=0.0)
    for r in range(rows):
        # The streams the site projects: the written-back ones, from one fused
        # multiply-add and one rounding.
        for j in range(HC):
            for d in range(hidden):
                var s = Float64(
                    streams_h[r * k + j * hidden + d].cast[DType.float32]()
                )
                var m = s
                comptime if write_back:
                    var yv = Float64(y_h[r * hidden + d].cast[DType.float32]())
                    m = Float64(
                        Scalar[DType.bfloat16](
                            Float32(
                                Float64(post_h[r * 2 * HC + HC + j]) * yv + s
                            )
                        ).cast[DType.float32]()
                    )
                    var got = Float64(
                        new_h[r * k + j * hidden + d].cast[DType.float32]()
                    )
                    if got != m:
                        bad_streams += 1
                model[j * hidden + d] = m
        var dots = List[Float64](length=num_mix, fill=0.0)
        var squares = 0.0
        for c in range(k):
            var x = model[c]
            squares += x * x
            for m in range(num_mix):
                dots[m] += x * Float64(fn_h[m * k + c])
        var inv_rms = 1 / sqrt(squares / Float64(k) + Float64(RMS_EPS))
        for m in range(num_mix):
            var band = m // HC
            var g = _sigmoid(
                dots[m] * inv_rms * Float64(scale_h[band]) + Float64(base_h[m])
            )
            var want = (Float64(MAGNITUDE) * g if band else g) + Float64(HC_EPS)
            var err = abs(Float64(gates_o[r * num_mix + m]) - want)
            worst_gate = max(worst_gate, err)
            if not (err <= GATE_TOL * max(1.0, abs(want))):
                bad_gates += 1

        # The output from the kernel's own `pre`, with its roundings.
        var exact = List[Float64](length=hidden, fill=0.0)
        var sum_sq = 0.0
        for d in range(hidden):
            for j in range(HC):
                exact[d] += (
                    Float64(gates_o[r * num_mix + j]) * model[j * hidden + d]
                )
            var c = _bf16(exact[d])
            sum_sq += c * c
        var factor = 1 / sqrt(sum_sq / Float64(hidden) + Float64(NORM_EPS))
        for d in range(hidden):
            var g = Float64(gamma_h[d].cast[DType.float32]())
            var got = Float64(out_h[r * hidden + d].cast[DType.float32]())
            var ok = False
            for nudge in [0.0, 1e-5, -1e-5]:
                var want = _bf16(
                    _bf16(_bf16(exact[d] * (1 + nudge)) * factor) * g
                )
                ok = (
                    ok
                    or abs(got - want) <= max(abs(got), abs(want)) / 64 + 1e-6
                )
            # An infinite `got` would pass the relative bound above.
            if not (ok and isfinite(got)):
                bad_out += 1
    print(
        "  hidden ",
        hidden,
        " num_mix ",
        num_mix,
        " cluster ",
        cluster,
        " write_back ",
        write_back,
        " dispatch ",
        dispatch,
        " rows ",
        rows,
        ": streams off ",
        bad_streams,
        ", gates off ",
        bad_gates,
        " (worst ",
        worst_gate,
        "), output off ",
        bad_out,
        sep="",
    )
    return bad_streams == 0 and bad_gates == 0 and bad_out == 0


def _device[
    T: DType
](
    ctx: DeviceContext, n: Int, seed: Int, lo: Float64, span: Float64
) raises -> DeviceBuffer[T]:
    var host = ctx.enqueue_create_host_buffer[T](n)
    for i in range(n):
        host[i] = Scalar[T](Float32(lo + span * _hashed(seed, i)))
    var device = ctx.enqueue_create_buffer[T](n)
    ctx.enqueue_copy(device, host)
    return device^


def _bits_differ[
    T: DType
](a: DeviceBuffer[T], b: DeviceBuffer[T], n: Int) raises -> Int:
    """Elements of the first `n` whose bits differ between `a` and `b`."""
    var bad = 0
    with a.map_to_host() as ha, b.map_to_host() as hb:
        for i in range(n):
            var x = bitcast[DType.uint32](ha[i].cast[DType.float32]())
            var y = bitcast[DType.uint32](hb[i].cast[DType.float32]())
            if x != y:
                bad += 1
    return bad


def check_batch_invariance[
    hidden: Int, num_mix: Int, write_back: Bool
](ctx: DeviceContext, small: Int, large: Int) raises -> Bool:
    """Runs `ihc_fused_pre` on the first `small` rows of a `large`-row batch
    and on the whole batch, which take different cluster widths; returns
    whether the first `small` rows match bit for bit in every output."""
    comptime k = HC * hidden
    comptime bands = num_mix // HC
    assert_true(
        small <= IHC_FUSED_DECODE_ROWS < large,
        "the two runs must take different cluster widths",
    )
    var streams = _device[DType.bfloat16](ctx, large * k, 11, 0, 3.4641)
    var y = _device[DType.bfloat16](ctx, large * hidden, 12, 0, 3.4641)
    var prev = _device[DType.float32](ctx, large * 2 * HC, 13, 1, 2)
    var proj = _device[DType.float32](
        ctx, num_mix * k, 7, 0, 3.4641 / sqrt(Float64(k))
    )
    var base = _device[DType.float32](ctx, num_mix, 8, 0, 1)
    var scale = _device[DType.float32](ctx, bands, 9, 0.75, 0.5)
    var gamma = _device[DType.bfloat16](ctx, hidden, 10, 1, 0.4)
    var new = List[DeviceBuffer[DType.bfloat16]]()
    var normed = List[DeviceBuffer[DType.bfloat16]]()
    var gates = List[DeviceBuffer[DType.float32]]()
    for rows in [small, large]:
        var new_d = ctx.enqueue_create_buffer[DType.bfloat16](large * k)
        var out_d = ctx.enqueue_create_buffer[DType.bfloat16](large * hidden)
        var gates_d = ctx.enqueue_create_buffer[DType.float32](large * num_mix)
        new_d.enqueue_fill(SENTINEL.cast[DType.bfloat16]())
        out_d.enqueue_fill(SENTINEL.cast[DType.bfloat16]())
        gates_d.enqueue_fill(SENTINEL)
        ihc_fused_pre[hidden, num_mix, write_back](
            TileTensor(new_d, row_major((rows, Idx[HC], Idx[hidden]))),
            TileTensor(out_d, row_major((rows, Idx[hidden]))),
            TileTensor(gates_d, row_major((rows, Idx[num_mix]))),
            TileTensor(
                streams, row_major((rows, Idx[HC], Idx[hidden]))
            ).as_imm(),
            TileTensor(y, row_major((rows, Idx[hidden]))).as_imm(),
            TileTensor(prev, row_major((rows, Idx[2 * HC]))).as_imm(),
            TileTensor(proj, row_major((Idx[num_mix], Idx[k]))).as_imm(),
            TileTensor(base, row_major((Idx[num_mix],))).as_imm(),
            TileTensor(scale, row_major((Idx[bands],))).as_imm(),
            TileTensor(gamma, row_major((Idx[hidden],))).as_imm(),
            MAGNITUDE,
            HC_EPS,
            RMS_EPS,
            NORM_EPS,
            ctx,
        )
        new.append(new_d^)
        normed.append(out_d^)
        gates.append(gates_d^)
    ctx.synchronize()
    var bad_gates = _bits_differ(gates[0], gates[1], small * num_mix)
    var bad_out = _bits_differ(normed[0], normed[1], small * hidden)
    var bad_streams = 0
    comptime if write_back:
        bad_streams = _bits_differ(new[0], new[1], small * k)
    print(
        "  batch invariance hidden ",
        hidden,
        " num_mix ",
        num_mix,
        " write_back ",
        write_back,
        ": rows ",
        small,
        " vs ",
        large,
        ": gates differ ",
        bad_gates,
        ", output differ ",
        bad_out,
        ", streams differ ",
        bad_streams,
        sep="",
    )
    return bad_gates == 0 and bad_out == 0 and bad_streams == 0


def main() raises:
    with DeviceContext() as ctx:
        var ok = True
        # No rows, one, a ragged tile edge, the draft passes and a long step.
        for rows in [0, 1, 17, 61, 300]:
            ok = run_case[3072, 8, 6, True](ctx, rows) and ok
            ok = run_case[3072, 4, 6, False](ctx, rows) and ok
            ok = run_case[6144, 8, 12, True](ctx, rows) and ok
            ok = run_case[3072, 8, 12, False, True](ctx, rows) and ok
        # A prefill chunk's worth of rows.
        ok = run_case[3072, 8, 12, True, True](ctx, 4093) and ok
        assert_true(ok, "a case is off")
        ok = check_batch_invariance[3072, 8, True](ctx, 16, 1024) and ok
        assert_true(ok, "a token's outputs depend on the batch size")
        print("All tests passed!")
