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

from max.gpu.host import DeviceContext
from layout import Idx, TileTensor, row_major
from layout._fillers import random
from linalg.grouped_matmul_mxfp8 import grouped_matmul_mxfp8
from std.memory import bitcast
from std.testing import assert_almost_equal

from std.utils import IndexList


def _weight_value(index: Int) -> Float32:
    """A weight whose float8_e4m3fn encoding is exact.

    Held as the float32 the reference multiplies rather than the byte, so the
    reference and the kernel can agree only through the stored encoding.
    """
    match index % 5:
        case 1:
            return Float32(-0.5)
        case 2:
            return Float32(1.0)
        case 3:
            return Float32(-2.0)
        case 4:
            return Float32(0.25)
        case _:
            return Float32(0.75)


def _scale_slot(index: Int) -> Int:
    return index % 4


def _scale_byte(slot: Int) -> UInt8:
    """The E8M0 encoding of one of the four test scales."""
    match slot:
        case 1:
            return 128
        case 2:
            return 129
        case 3:
            return 126
        case _:
            return 127


def _scale_value(slot: Int) -> Float32:
    """The value each test scale byte must decode to.

    Written out as powers of two rather than derived the way the kernel's
    conversion derives them, and slot 3 covers a negative power so an off-by-one
    in the bias shows up.
    """
    match slot:
        case 1:
            return Float32(2.0)
        case 2:
            return Float32(4.0)
        case 3:
            return Float32(0.5)
        case _:
            return Float32(1.0)


def test_grouped_matmul_mxfp8[
    num_experts: Int,
    expert_shape: IndexList[2],
](
    expert_ids: List[Int],
    num_tokens_by_expert: List[Int],
    ctx: DeviceContext,
) raises:
    """Compares the grouped MXFP8 weight matmul against a scalar reference.

    The reference multiplies each `float8_e4m3fn` weight by its 32-element
    block scale and dots it with the activation row, so it covers the block
    width, the E8M0 bias and the row-block passes.
    """
    print(
        t"Testing grouped MXFP8 matmul: {len(num_tokens_by_expert)} groups of"
        t" shape {expert_shape} over {num_experts} experts"
    )
    print("tokens:", end="")
    for i in range(len(num_tokens_by_expert)):
        print(num_tokens_by_expert[i], end=" ")
    print("expert ids:", end="")
    for i in range(len(expert_ids)):
        print(expert_ids[i], end=" ")
    print()

    comptime a_type = DType.bfloat16
    comptime c_type = DType.bfloat16
    comptime N = expert_shape[0]
    comptime K = expert_shape[1]
    comptime block = 32
    var num_active_experts = len(num_tokens_by_expert)

    var total_num_tokens = 0
    for i in range(len(num_tokens_by_expert)):
        total_num_tokens += num_tokens_by_expert[i]

    var a_size = total_num_tokens * K
    var b_size = num_experts * N * K
    var b_scales_size = num_experts * N * (K // block)
    var c_size = total_num_tokens * N

    var a_host_ptr = List(length=a_size, fill=Scalar[a_type](0))
    var b_host_ptr = List(length=b_size, fill=Scalar[.float8_e4m3fn](0))
    var b_scales_host_ptr = List(
        length=b_scales_size, fill=Scalar[.float8_e8m0fnu](0.0)
    )
    var c_host_ptr = List(length=c_size, fill=Scalar[c_type](0))
    var c_ref_host_ptr = List(length=c_size, fill=Scalar[c_type](0))
    var a_offsets_host_ptr = List(length=num_active_experts + 1, fill=UInt32(0))
    var expert_ids_host_ptr = List(length=num_active_experts, fill=Int32(0))

    var a_host = TileTensor(a_host_ptr, row_major(total_num_tokens, Idx[K]))
    var b_host = TileTensor(b_host_ptr, row_major[num_experts, N, K]())
    var b_scales_host = TileTensor(
        b_scales_host_ptr, row_major[num_experts, N, K // block]()
    )
    var c_host = TileTensor(c_host_ptr, row_major(total_num_tokens, Idx[N]))
    var c_ref_host = TileTensor(
        c_ref_host_ptr, row_major(total_num_tokens, Idx[N])
    )

    a_offsets_host_ptr[0] = 0
    for i in range(num_active_experts):
        a_offsets_host_ptr[i + 1] = a_offsets_host_ptr[i] + UInt32(
            num_tokens_by_expert[i]
        )
        expert_ids_host_ptr[i] = Int32(expert_ids[i])

    random(a_host)
    for e in range(num_experts):
        for n in range(N):
            for k in range(K):
                b_host[e, n, k] = Scalar[.float8_e4m3fn](
                    _weight_value(e + n + k)
                )
            for g in range(K // block):
                b_scales_host[e, n, g] = bitcast[.float8_e8m0fnu](
                    _scale_byte(_scale_slot(e + n + g))
                )

    for e in range(num_active_experts):
        var expert = expert_ids[e]
        if expert < 0:
            for m in range(
                Int(a_offsets_host_ptr[e]), Int(a_offsets_host_ptr[e + 1])
            ):
                for n in range(N):
                    c_ref_host[m, n] = Scalar[c_type](0)
            continue
        for m in range(
            Int(a_offsets_host_ptr[e]), Int(a_offsets_host_ptr[e + 1])
        ):
            for n in range(N):
                var accum = Float32(0)
                for k in range(K):
                    var weight = _weight_value(expert + n + k) * _scale_value(
                        _scale_slot(expert + n + Int(k // block))
                    )
                    accum += Float32(a_host[m, k]) * weight
                c_ref_host[m, n] = Scalar[c_type](accum)

    var a_dev_buffer = ctx.enqueue_create_buffer[a_type](a_size)
    var b_dev_buffer = ctx.enqueue_create_buffer[.float8_e4m3fn](b_size)
    var b_scales_dev_buffer = ctx.enqueue_create_buffer[.float8_e8m0fnu](
        b_scales_size
    )
    var c_dev_buffer = ctx.enqueue_create_buffer[c_type](c_size)
    var a_offsets_dev_buffer = ctx.enqueue_create_buffer[.uint32](
        num_active_experts + 1
    )
    var expert_ids_dev_buffer = ctx.enqueue_create_buffer[.int32](
        num_active_experts
    )

    var a_dev = TileTensor(a_dev_buffer, row_major(total_num_tokens, K))
    var b_dev = TileTensor(b_dev_buffer, row_major[num_experts, N, K]())
    var b_scales_dev = TileTensor(
        b_scales_dev_buffer, row_major[num_experts, N, K // block]()
    )
    var c_dev = TileTensor(c_dev_buffer, row_major(total_num_tokens, N))
    var a_offsets_dev = TileTensor(
        a_offsets_dev_buffer, row_major(num_active_experts + 1)
    )
    var expert_ids_dev = TileTensor(
        expert_ids_dev_buffer, row_major(num_active_experts)
    )

    ctx.enqueue_copy(a_dev_buffer, a_host_ptr)
    ctx.enqueue_copy(b_dev_buffer, b_host_ptr)
    ctx.enqueue_copy(b_scales_dev_buffer, b_scales_host_ptr)
    ctx.enqueue_copy(a_offsets_dev_buffer, a_offsets_host_ptr)
    ctx.enqueue_copy(expert_ids_dev_buffer, expert_ids_host_ptr)

    grouped_matmul_mxfp8(
        c_dev,
        a_dev,
        b_dev,
        b_scales_dev,
        a_offsets_dev,
        expert_ids_dev,
        num_active_experts,
        ctx,
    )

    ctx.enqueue_copy(c_host_ptr, c_dev_buffer)
    ctx.synchronize()
    _ = a_host_ptr^
    _ = b_host_ptr^
    _ = b_scales_host_ptr^
    _ = a_offsets_host_ptr^
    _ = expert_ids_host_ptr^

    var rtol = 1e-2
    for m in range(total_num_tokens):
        for n in range(N):
            var expect = c_ref_host[m, n][0]
            var actual = c_host[m, n][0]
            assert_almost_equal(
                actual, expect, msg=String(t"m: {m} n: {n}"), rtol=rtol
            )

    print("✓ Grouped MXFP8 matmul matches the scalar reference")


def main() raises:
    with DeviceContext() as ctx:
        # Decode-shaped: a few rows per group.
        test_grouped_matmul_mxfp8[num_experts=8, expert_shape=(256, 512)](
            expert_ids=[2, 0, 4, 6], num_tokens_by_expert=[3, 1, 2, 4], ctx=ctx
        )

        # An inactive slot (id -1) must come out as zeros.
        test_grouped_matmul_mxfp8[num_experts=8, expert_shape=(256, 512)](
            expert_ids=[1, -1, 2, 3], num_tokens_by_expert=[2, 3, 1, 6], ctx=ctx
        )

        # A ragged N, a group one row tall, and a K that is not a power of two.
        test_grouped_matmul_mxfp8[num_experts=4, expert_shape=(200, 384)](
            expert_ids=[3, 1, 0, 2], num_tokens_by_expert=[1, 2, 7, 1], ctx=ctx
        )

        # Row-block passes: 40 rows is a whole number of blocks, 20 leaves a
        # partial one, and N leaves a partial weight tile.
        test_grouped_matmul_mxfp8[num_experts=8, expert_shape=(86, 384)](
            expert_ids=[7, 2], num_tokens_by_expert=[40, 20], ctx=ctx
        )

        print()
        print("All grouped MXFP8 tests passed.")
