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
"""The weighted indexer query op against the chain it replaces.

`indexer_q_rope_weights_quantize` with a float32 table and the trailing
columns rotated must store the bytes `rope_ragged` (interleaved, rope last,
float32 table) followed by `quantize_dynamic_scaled_fp8` with an E8M0 scale
per head stores, repeated to the scorer's heads, and weights equal to the
float32 products `head_weight * weight_scale * scale`, a copy's taking a
zero. The query and the head weights are read out of wider rows whose other
columns hold NaN, and a row past the last offset holds NaN too, so a read
outside a head's own channels shows up as a non-finite scale. An fp64
rotation bounds the FP8 query by the format's rounding.

The cases cover decode (one row per request, far into the table) and ragged
prefill with an empty and a one-row request, at prime row counts.
"""

from std.math import cos, sin
from std.memory import bitcast
from std.testing import assert_equal, assert_true
from layout import Coord, Idx, TileTensor, row_major
from layout.layout import Layout
from linalg.fp8_quantization import quantize_dynamic_scaled_fp8
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from nn.indexer_qk_quantize import indexer_q_rope_weights_quantize
from nn.rope import rope_ragged

comptime _HEAD_DIM = 128
comptime _HEADS = 16
comptime _COPIES = 2
comptime _SCORER = _HEADS * _COPIES
comptime _ROPE = 64
comptime _POSITIONS = 4200
comptime _Q_COL = 128
"""Where the index query starts in each row of the wider projection."""
comptime _Q_STRIDE = _Q_COL + _HEADS * _HEAD_DIM + 64
comptime _W_COL = 128
"""Where the head weights start in each row of the stacked key projection."""
comptime _W_STRIDE = _W_COL + _HEADS
comptime _EMPTY = UInt8(0xA5)
comptime _EMPTY_WEIGHT = Float32(-7.0)
comptime _WEIGHT_SCALE = Float32(0.022097086912079608)
"""`16 ** -0.5 * 128 ** -0.5` as float32."""


def _q_value(row: Int, head: Int, col: Int) -> BFloat16:
    """Heads of very different magnitudes, signs mixed; one head all zero."""
    if row == 0 and head == 3:
        return BFloat16(0)
    var magnitude = Float32(1 << ((row * 5 + head) % 13)) / 256
    var level = Float32((row * 31 + head * 7 + col * 13) % 211 - 105) / 105
    return (level * magnitude).cast[.bfloat16]()


def _weight_value(row: Int, head: Int) -> BFloat16:
    return (Float32((row * 17 + head * 29) % 41 - 20) / 7).cast[.bfloat16]()


def _fill_freqs[dtype: DType](mut freqs: HostBuffer[dtype], theta: Float64):
    """Interleaved cos and sin, rounded through BF16 as the model rounds."""
    for pos in range(_POSITIONS):
        for i in range(_ROPE // 2):
            var inv = theta ** (-Float64(2 * i) / Float64(_ROPE))
            var angle = Float64(pos) * inv
            freqs[pos * _ROPE + 2 * i] = (
                cos(angle).cast[.bfloat16]().cast[dtype]()
            )
            freqs[pos * _ROPE + 2 * i + 1] = (
                sin(angle).cast[.bfloat16]().cast[dtype]()
            )


def _case[
    rows: Int, rope_tail: Bool, freq_dtype: DType
](ctx: DeviceContext, lengths: List[Int], starts: List[Int]) raises:
    """One launch over `rows` rows, the last one past the offsets.

    `lengths` and `starts` give each request's rows and cache position.
    """
    comptime live = rows - 1
    var batch = len(lengths)
    var nan = BFloat16(Float32(0) / Float32(0))

    var q = ctx.enqueue_create_host_buffer[.bfloat16](rows * _Q_STRIDE)
    var hw = ctx.enqueue_create_host_buffer[.bfloat16](rows * _W_STRIDE)
    var packed = ctx.enqueue_create_host_buffer[.bfloat16](
        live * _HEADS * _HEAD_DIM
    )
    var freqs = ctx.enqueue_create_host_buffer[freq_dtype](_POSITIONS * _ROPE)
    var offsets = ctx.enqueue_create_host_buffer[.uint32](batch + 1)
    var start_pos = ctx.enqueue_create_host_buffer[.uint32](batch)
    for i in range(rows * _Q_STRIDE):
        q[i] = nan
    for i in range(rows * _W_STRIDE):
        hw[i] = nan
    for row in range(live):
        for head in range(_HEADS):
            hw[row * _W_STRIDE + _W_COL + head] = _weight_value(row, head)
            for col in range(_HEAD_DIM):
                var v = _q_value(row, head, col)
                q[row * _Q_STRIDE + _Q_COL + head * _HEAD_DIM + col] = v
                packed[(row * _HEADS + head) * _HEAD_DIM + col] = v
    _fill_freqs(freqs, 10000.0)
    offsets[0] = 0
    var total = 0
    for b in range(batch):
        total += lengths[b]
        offsets[b + 1] = UInt32(total)
        start_pos[b] = UInt32(starts[b])
    assert_equal(total, live)

    var d_q = ctx.enqueue_create_buffer[.bfloat16](rows * _Q_STRIDE)
    var d_hw = ctx.enqueue_create_buffer[.bfloat16](rows * _W_STRIDE)
    var d_packed = ctx.enqueue_create_buffer[.bfloat16](len(packed))
    var d_freqs = ctx.enqueue_create_buffer[freq_dtype](_POSITIONS * _ROPE)
    var d_offsets = ctx.enqueue_create_buffer[.uint32](batch + 1)
    var d_start = ctx.enqueue_create_buffer[.uint32](batch)
    var d_q_out = ctx.enqueue_create_buffer[.uint8](rows * _SCORER * _HEAD_DIM)
    var d_w_out = ctx.enqueue_create_buffer[.float32](rows * _SCORER)
    ctx.enqueue_copy(dst_buf=d_q, src_buf=q)
    ctx.enqueue_copy(dst_buf=d_hw, src_buf=hw)
    ctx.enqueue_copy(dst_buf=d_packed, src_buf=packed)
    ctx.enqueue_copy(dst_buf=d_freqs, src_buf=freqs)
    ctx.enqueue_copy(dst_buf=d_offsets, src_buf=offsets)
    ctx.enqueue_copy(dst_buf=d_start, src_buf=start_pos)
    d_q_out.enqueue_fill(_EMPTY)
    d_w_out.enqueue_fill(_EMPTY_WEIGHT)

    var q_in = TileTensor(
        d_q.unsafe_ptr().unsafe_offset(_Q_COL),
        Layout(
            (Idx[rows], Idx[_HEADS], Idx[_HEAD_DIM]),
            (Idx[_Q_STRIDE], Idx[_HEAD_DIM], Idx[1]),
        ),
    ).as_imm()
    var hw_in = TileTensor(
        d_hw.unsafe_ptr().unsafe_offset(_W_COL),
        Layout((Idx[rows], Idx[_HEADS]), (Idx[_W_STRIDE], Idx[1])),
    ).as_imm()
    var freqs_in = TileTensor(
        d_freqs, row_major(Idx[_POSITIONS], Idx[_ROPE])
    ).as_imm()
    var offsets_in = TileTensor(d_offsets, row_major(batch + 1)).as_imm()
    var start_in = TileTensor(d_start, row_major(batch)).as_imm()
    indexer_q_rope_weights_quantize[_ROPE, rope_tail](
        TileTensor(
            rebind[MutPointer[Scalar[.float8_e4m3fn], MutAnyOrigin]](
                d_q_out.unsafe_ptr()
            ),
            row_major(Idx[rows], Idx[_SCORER], Idx[_HEAD_DIM]),
        ),
        TileTensor(d_w_out, row_major(Idx[rows], Idx[_SCORER])),
        q_in,
        hw_in,
        _WEIGHT_SCALE,
        freqs_in,
        offsets_in,
        start_in,
        ctx,
    )

    # The reference: the packed live rows through the chain the op replaces.
    comptime row_width = _HEADS * _HEAD_DIM
    var d_x = ctx.enqueue_create_buffer[.bfloat16](len(packed))
    var d_q_ref = ctx.enqueue_create_buffer[.uint8](live * row_width)
    var d_scale_ref = ctx.enqueue_create_buffer[.uint8](_HEADS * live)
    var head_shape = row_major(Idx[live], Idx[_HEADS], Idx[_HEAD_DIM])
    var roped = TileTensor(d_x, head_shape)

    @inline(.always)
    def output_fn[
        width: SIMDLength, alignment: Int
    ](idx: Coord, val: SIMD[.bfloat16, width]) {var roped} -> None:
        roped.store(idx, val)

    rope_ragged[
        .bfloat16, freq_dtype, interleaved=True, rope_first=not rope_tail
    ](
        x=TileTensor(d_packed, head_shape).as_unsafe_any_origin(),
        input_row_offsets=offsets_in.as_unsafe_any_origin(),
        start_pos=start_in.as_unsafe_any_origin(),
        freqs_cis=freqs_in.as_unsafe_any_origin(),
        context=ctx,
        output_fn=output_fn,
    )
    var x = TileTensor(d_x, row_major(Idx[live], Idx[row_width]))

    @inline(.always)
    def input_fn[
        width: Int, alignment: Int
    ](row: Int, col: Int) {var x} -> SIMD[.bfloat16, width]:
        return x.load[width=width, alignment=alignment]((row, col))

    quantize_dynamic_scaled_fp8[
        in_dtype=.bfloat16,
        group_size_or_per_token=_HEAD_DIM,
        num_cols=row_width,
    ](
        input_fn,
        TileTensor(
            rebind[MutPointer[Scalar[.float8_e4m3fn], MutAnyOrigin]](
                d_q_ref.unsafe_ptr()
            ),
            row_major(Idx[live], Idx[row_width]),
        ),
        TileTensor(
            rebind[MutPointer[Scalar[.float8_e8m0fnu], MutAnyOrigin]](
                d_scale_ref.unsafe_ptr()
            ),
            row_major(Idx[_HEADS], Idx[live]),
        ),
        1200.0,
        ctx,
        live,
    )

    var q_out = ctx.enqueue_create_host_buffer[.uint8](len(d_q_out))
    var w_out = ctx.enqueue_create_host_buffer[.float32](len(d_w_out))
    var q_ref = ctx.enqueue_create_host_buffer[.uint8](live * row_width)
    var scale_ref = ctx.enqueue_create_host_buffer[.uint8](_HEADS * live)
    var rotated = ctx.enqueue_create_host_buffer[.bfloat16](len(packed))
    ctx.enqueue_copy(dst_buf=q_out, src_buf=d_q_out)
    ctx.enqueue_copy(dst_buf=w_out, src_buf=d_w_out)
    ctx.enqueue_copy(dst_buf=q_ref, src_buf=d_q_ref)
    ctx.enqueue_copy(dst_buf=scale_ref, src_buf=d_scale_ref)
    ctx.enqueue_copy(dst_buf=rotated, src_buf=d_x)
    ctx.synchronize()

    var batch_of = List[Int]()
    for b in range(batch):
        for _ in range(lengths[b]):
            batch_of.append(b)
    comptime rope_start = _HEAD_DIM - _ROPE if rope_tail else 0
    var worst = Float64(0)
    for row in range(rows):
        for out_head in range(_SCORER):
            var head = out_head % _HEADS
            var base = (row * _SCORER + out_head) * _HEAD_DIM
            if row >= live:
                for col in range(_HEAD_DIM):
                    assert_equal(q_out[base + col], _EMPTY)
                assert_equal(w_out[row * _SCORER + out_head], _EMPTY_WEIGHT)
                continue
            var ref_base = (row * _HEADS + head) * _HEAD_DIM
            for col in range(_HEAD_DIM):
                assert_equal(q_out[base + col], q_ref[ref_base + col])
            var scale = bitcast[.float8_e8m0fnu](
                scale_ref[head * live + row]
            ).cast[.float32]()
            var weight = (
                _weight_value(row, head).cast[.float32]()
                * _WEIGHT_SCALE
                * scale
            )
            if out_head >= _HEADS:
                weight = 0
            assert_equal(
                bitcast[.uint32](w_out[row * _SCORER + out_head]),
                bitcast[.uint32](weight),
            )
            if out_head >= _HEADS:
                continue
            # The fp64 rotation, against the dequantized FP8 head: a BF16
            # and an E4M3 rounding of each value, and E4M3's subnormal step.
            var b = batch_of[row]
            var pos = starts[b] + row - Int(offsets[b])
            for col in range(0, _HEAD_DIM, 2):
                var xe = _q_value(row, head, col).cast[.float64]()
                var xo = _q_value(row, head, col + 1).cast[.float64]()
                var re = xe
                var im = xo
                # The rotation rounds its products and sums in the table's
                # dtype, which a cancelling sum does not shrink.
                var spread = Float64(0)
                if col >= rope_start and col < rope_start + _ROPE:
                    var f = pos * _ROPE + col - rope_start
                    var c = freqs[f].cast[.float64]()
                    var s = freqs[f + 1].cast[.float64]()
                    re = xe * c - xo * s
                    im = xo * c + xe * s
                    spread = (abs(xe) + abs(xo)) * (
                        2.0**-7 if freq_dtype == .bfloat16 else 2.0**-22
                    )
                comptime for k in range(2):
                    var exact = re if k == 0 else im
                    var got = (
                        bitcast[.float8_e4m3fn](q_out[base + col + k]).cast[
                            .float64
                        ]()
                        * scale.cast[.float64]()
                    )
                    var bound = (
                        (abs(exact) + spread) * (2.0**-4 + 2.0**-8)
                        + spread
                        + scale.cast[.float64]() * 2.0**-9
                    )
                    var err = abs(got - exact)
                    assert_true(
                        err <= bound,
                        String(
                            t"row {row} head {head} col {col + k}: {got} vs"
                            t" {exact}"
                        ),
                    )
                    # Above E4M3's subnormal range the error is relative.
                    if abs(exact) > scale.cast[.float64]() * 2.0**-5:
                        worst = max(worst, err / abs(exact))
    _ = rotated^
    _ = d_x^
    print(
        t"[PASS] rows={rows} requests={batch} tail={rope_tail}"
        t" table={freq_dtype} worst_rel={worst}"
    )


def main() raises:
    with DeviceContext() as ctx:
        # Decode: one row per request, far into the table.
        _case[4, True, .float32](ctx, [1, 1, 1], [4130, 17, 0])
        # Prefill, ragged, with an empty and a one-row request.
        _case[132, True, .float32](ctx, [0, 1, 61, 69], [0, 300, 5, 2900])
        _case[132, True, .bfloat16](ctx, [0, 1, 61, 69], [0, 300, 5, 2900])
        _case[132, False, .float32](ctx, [70, 61], [11, 0])
        # Long prefill: enough rotated values to reach BF16 ties.
        _case[1032, True, .float32](ctx, [1031], [3000])
