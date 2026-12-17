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
# `moe_expert_ffn` against a host reference. The reference rounds to bfloat16
# where the kernel stores bfloat16: after each matmul, after each bias add and
# after the activation. `moe_expert_bias_add` is also tested alone, on widths
# and group layouts the matmuls can't take.

from std.math import exp, tanh
from std.random import random_float64, seed
from std.testing import TestSuite, assert_almost_equal, assert_equal
from std.utils.numerics import nan

from layout import Idx, TileTensor, row_major
from linalg.swiglu_activation import get_swiglu_activation
from max.gpu.host import DeviceContext
from nn.moe_expert_ffn import moe_expert_bias_add, moe_expert_ffn

comptime dtype = DType.bfloat16
comptime num_experts = 4


def _bf16(x: Float32) -> Float32:
    return x.cast[dtype]().cast[.float32]()


def _random_list(n: Int, scale: Float64) -> List[Scalar[dtype]]:
    var out = List[Scalar[dtype]](capacity=n)
    for _ in range(n):
        out.append(random_float64(-scale, scale).cast[dtype]())
    return out^


def _act[
    name: StaticString, alpha: Float32, limit: Float32
](gate: Float32, up: Float32) -> Float32:
    comptime match name:
        case "silu":
            return gate / (1 + exp(-gate)) * up
        case "swigluoai":
            var g = min(gate, limit)
            var u = up.clamp(-limit, limit)
            return g / (1 + exp(-alpha * g)) * (u + 1)
        case "gelu_tanh":
            var inner = 0.7978845608028654 * (
                gate + 0.044715 * gate * gate * gate
            )
            return 0.5 * gate * (1 + tanh(inner)) * up
        case _:
            comptime assert False, t"no reference for activation {name}"


def check[
    name: StaticString,
    alpha: Float32 = 0.0,
    limit: Float32 = 0.0,
    *,
    interleaved: Bool = False,
    has_gate_up_bias: Bool = False,
    has_down_bias: Bool = False,
    finalize: Bool = False,
    hidden: Int = 64,
    moe_dim: Int = 32,
](
    group_rows: Span[Int, _], group_experts: Span[Int, _], ctx: DeviceContext
) raises:
    comptime k = 2
    var groups = len(group_rows)
    var rows = 0
    var max_rows = 0
    for g in range(groups):
        rows += group_rows[g]
        max_rows = max(max_rows, group_rows[g])
    var tokens = rows // k

    var a = _random_list(rows * hidden, 1.0)
    var w_gate_up = _random_list(num_experts * 2 * moe_dim * hidden, 0.2)
    var w_down = _random_list(num_experts * hidden * moe_dim, 0.2)
    var gate_up_bias = _random_list(num_experts * 2 * moe_dim, 0.5)
    var down_bias = _random_list(num_experts * hidden, 0.5)
    var starts = List[UInt32](length=num_experts + 1, fill=0)
    var ids = List[Int32](length=num_experts, fill=-1)
    for g in range(groups):
        starts[g + 1] = starts[g] + UInt32(group_rows[g])
        ids[g] = Int32(group_experts[g])
    for g in range(groups, num_experts):
        starts[g + 1] = starts[g]
    var stats: List[UInt32] = [UInt32(max_rows), UInt32(groups)]
    # Token t's k-th row is row (t * 7 + k) mod rows: a permutation, since 7
    # and the even row counts below are coprime.
    var restore = List[UInt32](length=rows, fill=0)
    for i in range(rows):
        restore[i] = UInt32((i * 7) % rows)
    var router = List[Float32](length=tokens * k, fill=0)
    for i in range(tokens * k):
        router[i] = Float32(random_float64(0, 1))

    var row_expert = List[Int](length=rows, fill=-1)
    for g in range(groups):
        for r in range(Int(starts[g]), Int(starts[g + 1])):
            row_expert[r] = group_experts[g]
    var expert_out = List[Float32](length=rows * hidden, fill=0)
    for r in range(rows):
        var e = row_expert[r]
        var act = List[Float32](length=moe_dim, fill=0)
        for j in range(moe_dim):
            var gate_row = 2 * j if interleaved else j
            var up_row = 2 * j + 1 if interleaved else moe_dim + j
            var gate: Float32 = 0
            var up: Float32 = 0
            for h in range(hidden):
                var x = a[r * hidden + h].cast[.float32]()
                gate += (
                    x
                    * w_gate_up[(e * 2 * moe_dim + gate_row) * hidden + h].cast[
                        .float32
                    ]()
                )
                up += (
                    x
                    * w_gate_up[(e * 2 * moe_dim + up_row) * hidden + h].cast[
                        .float32
                    ]()
                )
            gate = _bf16(gate)
            up = _bf16(up)
            comptime if has_gate_up_bias:
                gate = _bf16(
                    gate
                    + gate_up_bias[e * 2 * moe_dim + gate_row].cast[.float32]()
                )
                up = _bf16(
                    up + gate_up_bias[e * 2 * moe_dim + up_row].cast[.float32]()
                )
            act[j] = _bf16(_act[name, alpha, limit](gate, up))
        for h in range(hidden):
            var acc: Float32 = 0
            for j in range(moe_dim):
                acc += (
                    act[j]
                    * w_down[(e * hidden + h) * moe_dim + j].cast[.float32]()
                )
            var out = _bf16(acc)
            comptime if has_down_bias:
                out = _bf16(out + down_bias[e * hidden + h].cast[.float32]())
            expert_out[r * hidden + h] = out

    var out_rows = tokens if finalize else rows
    var want = List[Float32](length=out_rows * hidden, fill=0)
    comptime if finalize:
        for t in range(tokens):
            for h in range(hidden):
                var acc: Float32 = 0
                for j in range(k):
                    var r = Int(restore[t * k + j])
                    acc += router[t * k + j] * expert_out[r * hidden + h]
                want[t * hidden + h] = _bf16(acc)
    else:
        want = expert_out^

    var a_d = ctx.enqueue_create_buffer[dtype](len(a))
    var w_gate_up_d = ctx.enqueue_create_buffer[dtype](len(w_gate_up))
    var w_down_d = ctx.enqueue_create_buffer[dtype](len(w_down))
    var gate_up_bias_d = ctx.enqueue_create_buffer[dtype](len(gate_up_bias))
    var down_bias_d = ctx.enqueue_create_buffer[dtype](len(down_bias))
    var starts_d = ctx.enqueue_create_buffer[.uint32](num_experts + 1)
    var ids_d = ctx.enqueue_create_buffer[.int32](num_experts)
    var stats_d = ctx.enqueue_create_buffer[.uint32](2)
    var restore_d = ctx.enqueue_create_buffer[.uint32](rows)
    var router_d = ctx.enqueue_create_buffer[.float32](tokens * k)
    var out_d = ctx.enqueue_create_buffer[dtype](out_rows * hidden)
    # A row the kernel doesn't write then fails the comparison.
    var unwritten = List[Scalar[dtype]](
        length=out_rows * hidden, fill=nan[dtype]()
    )
    ctx.enqueue_copy(out_d, unwritten)
    ctx.enqueue_copy(a_d, a)
    ctx.enqueue_copy(w_gate_up_d, w_gate_up)
    ctx.enqueue_copy(w_down_d, w_down)
    ctx.enqueue_copy(gate_up_bias_d, gate_up_bias)
    ctx.enqueue_copy(down_bias_d, down_bias)
    ctx.enqueue_copy(starts_d, starts)
    ctx.enqueue_copy(ids_d, ids)
    ctx.enqueue_copy(stats_d, stats)
    ctx.enqueue_copy(restore_d, restore)
    ctx.enqueue_copy(router_d, router)

    moe_expert_ffn[
        activation=get_swiglu_activation[name, alpha, limit],
        interleaved=interleaved,
        has_gate_up_bias=has_gate_up_bias,
        has_down_bias=has_down_bias,
        finalize=finalize,
    ](
        TileTensor(out_d, row_major(out_rows, Idx[hidden])),
        TileTensor(a_d, row_major(rows, Idx[hidden])).as_imm(),
        TileTensor(
            w_gate_up_d, row_major[num_experts, 2 * moe_dim, hidden]()
        ).as_imm(),
        TileTensor(
            w_down_d, row_major[num_experts, hidden, moe_dim]()
        ).as_imm(),
        TileTensor(
            gate_up_bias_d, row_major[num_experts, 2 * moe_dim]()
        ).as_imm(),
        TileTensor(down_bias_d, row_major[num_experts, hidden]()).as_imm(),
        TileTensor(starts_d, row_major[num_experts + 1]()).as_imm(),
        TileTensor(ids_d, row_major[num_experts]()).as_imm(),
        TileTensor(stats_d, row_major[2]()).as_imm(),
        TileTensor(restore_d, row_major(rows)).as_imm(),
        TileTensor(router_d, row_major(tokens, Idx[k])).as_imm(),
        ctx,
    )
    var got = List[Scalar[dtype]](length=out_rows * hidden, fill=0)
    out_d.enqueue_copy_to(got)
    ctx.synchronize()
    for i in range(out_rows * hidden):
        assert_almost_equal(
            got[i].cast[.float32](),
            want[i],
            atol=3e-2,
            rtol=3e-2,
            msg=String(t"{name} at row {i // hidden}, column {i % hidden}"),
        )
    # The host lists' last uses are the async copies above.
    _ = a^
    _ = w_gate_up^
    _ = w_down^
    _ = gate_up_bias^
    _ = down_bias^
    _ = starts^
    _ = ids^
    _ = stats^
    _ = restore^
    _ = router^
    _ = unwritten^


def check_bias_add[width: Int](ctx: DeviceContext) raises:
    """Adds a bias over groups that include an empty one, an idle one with
    rows and rows past the last group, at a feature width of `width`."""
    comptime slots = 6
    # Slot 1 is empty, slot 2 is idle (expert -1) but holds rows, and slot 5
    # is unused. Two rows follow the last active group.
    var group_rows: List[Int] = [3, 0, 5, 4, 2]
    var group_experts: List[Int] = [1, 2, -1, 0, 3]
    comptime extra_rows = 2
    var groups = len(group_rows)
    var starts = List[UInt32](length=slots + 1, fill=0)
    var ids = List[Int32](length=slots, fill=-1)
    var max_rows = 0
    for g in range(groups):
        starts[g + 1] = starts[g] + UInt32(group_rows[g])
        ids[g] = Int32(group_experts[g])
        max_rows = max(max_rows, group_rows[g])
    for g in range(groups, slots):
        starts[g + 1] = starts[g]
    var rows = Int(starts[slots]) + extra_rows
    var stats: List[UInt32] = [UInt32(max_rows), UInt32(groups)]
    var x = _random_list(rows * width, 1.0)
    var bias = _random_list(num_experts * width, 0.5)

    var want = List[Float32](length=rows * width, fill=0)
    for r in range(rows):
        var expert = -1
        for g in range(groups):
            if r >= Int(starts[g]) and r < Int(starts[g + 1]):
                expert = group_experts[g]
        for c in range(width):
            var v = x[r * width + c].cast[.float32]()
            if expert >= 0:
                v = _bf16(v + bias[expert * width + c].cast[.float32]())
            want[r * width + c] = v

    var x_d = ctx.enqueue_create_buffer[dtype](len(x))
    var bias_d = ctx.enqueue_create_buffer[dtype](len(bias))
    var starts_d = ctx.enqueue_create_buffer[.uint32](slots + 1)
    var ids_d = ctx.enqueue_create_buffer[.int32](slots)
    var stats_d = ctx.enqueue_create_buffer[.uint32](2)
    ctx.enqueue_copy(x_d, x)
    ctx.enqueue_copy(bias_d, bias)
    ctx.enqueue_copy(starts_d, starts)
    ctx.enqueue_copy(ids_d, ids)
    ctx.enqueue_copy(stats_d, stats)
    moe_expert_bias_add(
        TileTensor(x_d, row_major(rows, Idx[width])),
        TileTensor(bias_d, row_major[num_experts, width]()).as_imm(),
        TileTensor(starts_d, row_major[slots + 1]()).as_imm(),
        TileTensor(ids_d, row_major[slots]()).as_imm(),
        TileTensor(stats_d, row_major[2]()).as_imm(),
        ctx,
    )
    var got = List[Scalar[dtype]](length=rows * width, fill=0)
    x_d.enqueue_copy_to(got)
    ctx.synchronize()
    for i in range(rows * width):
        assert_equal(
            got[i].cast[.float32](),
            want[i],
            msg=String(t"width {width}: row {i // width}, column {i % width}"),
        )
    # The host lists' last uses are the async copies above.
    _ = x^
    _ = bias^
    _ = starts^
    _ = ids^
    _ = stats^


def _group_rows() -> List[Int]:
    """Three active groups of the four slots; the fourth is idle."""
    return [6, 2, 8]


def _group_experts() -> List[Int]:
    return [2, 0, 3]


def test_silu() raises:
    seed(1)
    with DeviceContext() as ctx:
        check["silu"](_group_rows(), _group_experts(), ctx)


def test_swigluoai_interleaved_with_bias() raises:
    """For gpt-oss: swigluoai on interleaved gate and up rows, with biases."""
    seed(2)
    with DeviceContext() as ctx:
        check[
            "swigluoai",
            1.702,
            7.0,
            interleaved=True,
            has_gate_up_bias=True,
            has_down_bias=True,
        ](_group_rows(), _group_experts(), ctx)


def test_swigluoai_interleaved_with_gate_up_bias_only() raises:
    """For gpt-oss under tensor parallelism, which adds the down bias after
    the all-reduce."""
    seed(8)
    with DeviceContext() as ctx:
        check["swigluoai", 1.702, 7.0, interleaved=True, has_gate_up_bias=True](
            _group_rows(), _group_experts(), ctx
        )


def test_gate_up_bias_only_finalize() raises:
    seed(9)
    with DeviceContext() as ctx:
        check["silu", has_gate_up_bias=True, finalize=True](
            _group_rows(), _group_experts(), ctx
        )


def test_gelu_tanh_finalize() raises:
    """Gemma 4: gelu_tanh, combined per token."""
    seed(3)
    with DeviceContext() as ctx:
        check["gelu_tanh", finalize=True](_group_rows(), _group_experts(), ctx)


def test_bias_finalize() raises:
    seed(4)
    with DeviceContext() as ctx:
        check["silu", has_gate_up_bias=True, has_down_bias=True, finalize=True](
            _group_rows(), _group_experts(), ctx
        )


def test_bias_finalize_large_contractions() raises:
    """Contractions of 128 take the tiled AMD matmul, not its naive fallback."""
    seed(7)
    with DeviceContext() as ctx:
        check[
            "silu",
            has_gate_up_bias=True,
            has_down_bias=True,
            finalize=True,
            hidden=128,
            moe_dim=128,
        ](_group_rows(), _group_experts(), ctx)


def test_bias_add_scalar_width() raises:
    """An odd width takes the one-element path on every target."""
    seed(5)
    with DeviceContext() as ctx:
        check_bias_add[37](ctx)


def test_bias_add_vector_width() raises:
    seed(6)
    with DeviceContext() as ctx:
        check_bias_add[64](ctx)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
