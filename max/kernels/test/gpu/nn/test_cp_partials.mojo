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
"""Tests `cp_pack_partials` and `cp_merge_partials` against a host reference.

The pack is checked bit for bit: it is plain IEEE arithmetic -- the LSE floor,
the bfloat16 lane split, the copy -- with nothing the device rounds differently
than the host. The merge is checked bit for bit where its weights are exactly
representable (no rank with keys, which must merge to 0 rather than NaN), and
within a small relative tolerance on random LSEs, where the device's `exp`
(`exp2` hardware) and the host's differ in the last ulp.
"""

from std.math import abs, exp, max
from std.memory import bitcast
from std.random import random_ui64, seed
from std.testing import assert_equal, assert_true
from std.utils.numerics import neg_inf

from layout import TileTensor, row_major
from max.gpu.host import DeviceContext
from nn.attention.gpu.cp_partials import cp_merge_partials, cp_pack_partials


comptime _LSE_FLOOR = Float32(-1e30)
comptime _LN2 = Float32(0.6931471805599453)


def _bits[dtype: DType](v: Scalar[dtype]) -> Int:
    """The value's bit pattern, as the pack's byte-exact check reads it."""
    comptime if dtype == .bfloat16:
        return Int(bitcast[.uint16](v)[0])
    else:
        return Int(bitcast[.uint32](v)[0])


def _host_pack[
    dcp: Int, lanes: Int, dtype: DType
](
    output: List[Scalar[dtype]],
    lse: List[Float32],
    tokens: Int,
    heads: Int,
    depth: Int,
) raises -> List[Scalar[dtype]]:
    """The pack as the kernel computes it, on the host.

    Chunk `s` of token `t` is `[D + lanes, h]`: the output's features, then
    the LSE's lanes, each row one value per head.
    """
    var h = heads // dcp
    var width = depth + lanes
    var packed = List[Scalar[dtype]](capacity=tokens * dcp * width * h)
    for t in range(tokens):
        for s in range(dcp):
            for w in range(width):
                for j in range(h):
                    if w < depth:
                        packed.append(
                            output[(t * heads + s * h + j) * depth + w]
                        )
                    else:
                        var l = max(lse[t * heads + s * h + j], _LSE_FLOOR)
                        comptime for k in range(lanes):
                            var lane = l.cast[dtype]()
                            if w == depth + k:
                                packed.append(lane)
                            l = l - lane.cast[.float32]()
    return packed^


def _host_merge[
    dcp: Int, lanes: Int, dtype: DType
](
    packed: List[Scalar[dtype]],
    tokens: Int,
    heads: Int,
    depth: Int,
) raises -> List[Scalar[dtype]]:
    """The merge as the kernel computes it, on the host.

    The weights are the log-sum-exp ones: the lanes summed in float32 in lane
    order, the peak over the ranks, `exp((lse - peak) * ln2)` per rank over
    their sum, and the weighted outputs summed in rank order.
    """
    var width = depth + lanes
    var merged = List[Scalar[dtype]](capacity=tokens * heads * depth)
    var lse = List[Float32](capacity=dcp)
    var weight = List[Float32](capacity=dcp)
    for t in range(tokens):
        for j in range(heads):
            for s in range(dcp):
                var l = Float32(0)
                comptime for k in range(lanes):
                    l += packed[
                        ((t * dcp + s) * width + depth + k) * heads + j
                    ].cast[.float32]()
                lse.append(l)
            var peak = lse[0]
            for s in range(1, dcp):
                peak = max(peak, lse[s])
            var wsum = Float32(0)
            for s in range(dcp):
                var w = exp((lse[s] - peak) * _LN2)
                weight.append(w)
                wsum += w
            for s in range(dcp):
                weight[s] = weight[s] / wsum
            for d in range(depth):
                var acc = Float32(0)
                for s in range(dcp):
                    acc += (
                        packed[((t * dcp + s) * width + d) * heads + j].cast[
                            .float32
                        ]()
                        * weight[s]
                    )
                merged.append(acc.cast[dtype]())
            lse.clear()
            weight.clear()
    return merged^


def _check[
    dcp: Int, lanes: Int, dtype: DType
](
    label: String,
    out_host: List[Scalar[dtype]],
    lse_host: List[Float32],
    tokens: Int,
    heads: Int,
    depth: Int,
    exact: Bool,
    ctx: DeviceContext,
) raises:
    """Packs and merges on the device, against the host reference.

    `exact` compares bit patterns; the random cases pass `False` for a small
    relative tolerance instead, since the device's `exp` is `exp2` hardware
    and the host's is a polynomial, and they differ in the last ulp.
    """
    var h = heads // dcp
    var width = depth + lanes
    var packed_ref = _host_pack[dcp, lanes, dtype](
        out_host, lse_host, tokens, heads, depth
    )
    var merged_ref = _host_merge[dcp, lanes, dtype](
        packed_ref, tokens, h, depth
    )

    var out_dev = ctx.enqueue_create_buffer[dtype](tokens * heads * depth)
    with out_dev.map_to_host() as b:
        for i in range(tokens * heads * depth):
            b[i] = out_host[i]
    var lse_dev = ctx.enqueue_create_buffer[.float32](tokens * heads)
    with lse_dev.map_to_host() as b:
        for i in range(tokens * heads):
            b[i] = lse_host[i]
    var packed_dev = ctx.enqueue_create_buffer[dtype](tokens * dcp * width * h)
    cp_pack_partials[dcp, lanes, dtype](
        TileTensor(packed_dev, row_major(tokens, dcp, width * h)),
        TileTensor(out_dev, row_major(tokens, heads, depth)).as_imm(),
        TileTensor(lse_dev, row_major(tokens, heads)).as_imm(),
        ctx,
    )
    var packed_check = ctx.enqueue_create_host_buffer[dtype](
        tokens * dcp * width * h
    )
    ctx.enqueue_copy(packed_check, packed_dev)

    var merged_dev = ctx.enqueue_create_buffer[dtype](tokens * h * depth)
    cp_merge_partials[dcp, lanes, dtype](
        TileTensor(merged_dev, row_major(tokens, h, depth)),
        TileTensor(packed_dev, row_major(tokens, dcp, width * h)).as_imm(),
        TileTensor(packed_dev, row_major(tokens, dcp, width * h)).as_imm(),
        ctx,
    )
    var merged_check = ctx.enqueue_create_host_buffer[dtype](tokens * h * depth)
    ctx.enqueue_copy(merged_check, merged_dev)
    ctx.synchronize()

    var case_name = String(t"{label} dcp={dcp} lanes={lanes} dtype={dtype}")
    var tol: Float32
    comptime if dtype == .bfloat16:
        tol = Float32(1.0 / 64.0)
    else:
        tol = Float32(1e-5)
    for i in range(len(packed_ref)):
        var got = _bits(packed_check[i])
        var want = _bits(packed_ref[i])
        assert_equal(
            got,
            want,
            String(
                t"{case_name}: packed element {i} is bits {got}, want {want}"
            ),
        )
    for i in range(len(merged_ref)):
        var got = merged_check[i].cast[.float32]()
        var want = merged_ref[i].cast[.float32]()
        if exact:
            assert_equal(
                _bits(merged_check[i]),
                _bits(merged_ref[i]),
                String(
                    t"{case_name}: merged element {i} is bits"
                    t" {_bits(merged_check[i])}, want {_bits(merged_ref[i])}"
                ),
            )
        assert_true(
            abs(got - want) <= tol * max(abs(want), Float32(1.0)),
            String(
                t"{case_name}: merged element {i} is {got}, want {want} (bits"
                t" {_bits(merged_check[i])} vs {_bits(merged_ref[i])})"
            ),
        )

    _ = out_dev^
    _ = lse_dev^
    _ = packed_dev^
    _ = merged_dev^


def _random_output[dtype: DType]() -> Scalar[dtype]:
    """A random partial-attention value: an integer in [-2000, 2000] over 64."""
    return (Float32(Int(random_ui64(0, UInt64(4001))) - 2000) / 64.0).cast[
        dtype
    ]()


def _random_case[
    dcp: Int, lanes: Int, dtype: DType
](
    label: String,
    tokens: Int,
    heads: Int,
    depth: Int,
    ctx: DeviceContext,
) raises:
    """Random outputs and integer LSEs, some `-inf` for single heads."""
    var out = List[Scalar[dtype]](capacity=tokens * heads * depth)
    for _ in range(tokens * heads * depth):
        out.append(_random_output[dtype]())
    var lse = List[Float32](capacity=tokens * heads)
    for _ in range(tokens):
        for _ in range(heads):
            if random_ui64(0, UInt64(8)) == 0:
                lse.append(neg_inf[.float32]())  # no keys
            else:
                lse.append(Float32(Int(random_ui64(0, UInt64(41))) - 20))
    _check[dcp, lanes, dtype](label, out, lse, tokens, heads, depth, False, ctx)


def _no_rank_with_keys[
    dcp: Int, lanes: Int, dtype: DType
](tokens: Int, heads: Int, depth: Int, ctx: DeviceContext) raises:
    """No rank has keys: the floor keeps the weights finite, the merge 0.

    Every LSE is `-inf` and every output 0, as a group with no keys at all
    produces; the merge must be 0, not NaN.
    """
    var out = List[Scalar[dtype]](capacity=tokens * heads * depth)
    for _ in range(tokens * heads * depth):
        out.append(Scalar[dtype](0))
    var lse = List[Float32](capacity=tokens * heads)
    for _ in range(tokens * heads):
        lse.append(neg_inf[.float32]())
    _check[dcp, lanes, dtype](
        "no rank with keys", out, lse, tokens, heads, depth, True, ctx
    )


def _gated_case[
    dcp: Int, lanes: Int, dtype: DType
](tokens: Int, heads: Int, depth: Int, extra: Int, ctx: DeviceContext) raises:
    """The gated store: the merge times `sigmoid(gate)`, with the gate read as
    the last `h * D` columns of a row `extra` columns wider, as a fused input
    projection passes it."""
    var h = heads // dcp
    var out = List[Scalar[dtype]](capacity=tokens * heads * depth)
    for _ in range(tokens * heads * depth):
        out.append(_random_output[dtype]())
    var lse = List[Float32](capacity=tokens * heads)
    for _ in range(tokens * heads):
        lse.append(Float32(Int(random_ui64(0, UInt64(41))) - 20))
    var packed = _host_pack[dcp, lanes, dtype](out, lse, tokens, heads, depth)
    var merged_ref = _host_merge[dcp, lanes, dtype](packed, tokens, h, depth)

    var row = extra + h * depth
    var received_dev = ctx.enqueue_create_buffer[dtype](len(packed))
    with received_dev.map_to_host() as b:
        for i in range(len(packed)):
            b[i] = packed[i]
    var gate_host = List[Scalar[dtype]](capacity=tokens * row)
    for _ in range(tokens * row):
        gate_host.append(_random_output[dtype]() / 8)
    var gate_dev = ctx.enqueue_create_buffer[dtype](tokens * row)
    with gate_dev.map_to_host() as b:
        for i in range(tokens * row):
            b[i] = gate_host[i]
    var merged_dev = ctx.enqueue_create_buffer[dtype](tokens * h * depth)
    var width = depth + lanes
    cp_merge_partials[dcp, lanes, dtype, has_gate=True](
        TileTensor(merged_dev, row_major(tokens, h, depth)),
        TileTensor(received_dev, row_major(tokens, dcp, width * h)).as_imm(),
        TileTensor(gate_dev, row_major(tokens, row)).as_imm(),
        ctx,
    )
    var merged_check = ctx.enqueue_create_host_buffer[dtype](tokens * h * depth)
    ctx.enqueue_copy(merged_check, merged_dev)
    ctx.synchronize()

    var case_name = String(t"gated dcp={dcp} lanes={lanes} dtype={dtype}")
    for t in range(tokens):
        for c in range(h * depth):
            var i = t * h * depth + c
            var g = gate_host[t * row + extra + c].cast[.float32]()
            var sig = (1 / (1 + exp(-g))).cast[dtype]()
            var want = (merged_ref[i] * sig).cast[.float32]()
            var got = merged_check[i].cast[.float32]()
            assert_true(
                abs(got - want) <= Float32(1.0 / 32.0) * max(abs(want), 1.0),
                String(t"{case_name}: element {i} is {got}, want {want}"),
            )
    _ = received_dev^
    _ = gate_dev^
    _ = merged_dev^


def main() raises:
    seed(11)
    with DeviceContext() as ctx:
        # The K3.1 shape: 64 heads, a 512-wide output, groups of 8, in both
        # dtypes' lane splits.
        _random_case[8, 3, .bfloat16]("k31", 3, 64, 512, ctx)
        _random_case[8, 1, .float32]("k31", 3, 64, 512, ctx)
        # The negative control: no rank has keys, so the merge must be 0.
        _no_rank_with_keys[8, 3, .bfloat16](3, 64, 512, ctx)

        # The gated store, read from the tail of a wider row.
        _gated_case[8, 3, .bfloat16](3, 64, 512, 96, ctx)
        _gated_case[4, 1, .float32](2, 8, 13, 5, ctx)
