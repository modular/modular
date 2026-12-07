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
from linalg.grouped_matmul_nvfp4 import grouped_matmul_nvfp4
from std.testing import assert_almost_equal

from std.utils import IndexList
from std.utils.index import Index


def _pack_fp4_pair(low: UInt8, high: UInt8) -> UInt8:
    """Packs two 4-bit codes into one byte, low nibble first."""
    return (high & UInt8(0x0F)) << UInt8(4) | (low & UInt8(0x0F))


def _decode_nibble(byte: UInt8, high: Bool) -> Float32:
    """Decodes one packed E2M1 nibble to float32.

    Written as an explicit table of cases rather than the kernel's bit
    arithmetic, so the two agree only if both are right.
    """
    var nibble = (Int(byte) >> 4) if high else (Int(byte) & 0xF)
    var magnitude: Float32
    match nibble & 0x7:
        case 1:
            magnitude = Float32(0.5)
        case 2:
            magnitude = Float32(1.0)
        case 3:
            magnitude = Float32(1.5)
        case 4:
            magnitude = Float32(2.0)
        case 5:
            magnitude = Float32(3.0)
        case 6:
            magnitude = Float32(4.0)
        case 7:
            magnitude = Float32(6.0)
        case _:
            magnitude = Float32(0)
    return -magnitude if (nibble & 0x8) != 0 else magnitude


def _block_scale_value(index: Int) -> Float32:
    """A block scale that float8_e4m3fn holds exactly."""
    var slot = index % 4
    if slot == 1:
        return Float32(1.0)
    if slot == 2:
        return Float32(2.0)
    if slot == 3:
        return Float32(0.75)
    return Float32(0.5)


def test_grouped_matmul_nvfp4[
    num_experts: Int,
    expert_shape: IndexList[2],
](
    expert_ids: List[Int],
    num_tokens_by_expert: List[Int],
    ctx: DeviceContext,
) raises:
    """Compares the grouped NVFP4 weight matmul against a scalar reference.

    The reference decodes each packed nibble, multiplies in the block scale
    and the expert's outer scale, and dots it with the activation row, so it
    covers the packed-pair order, the 16-element scale blocks and the epilogue
    scaling the kernel applies.
    """
    print(
        t"Testing grouped NVFP4 matmul: {len(num_tokens_by_expert)} groups of"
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
    var num_active_experts = len(num_tokens_by_expert)

    var total_num_tokens = 0
    for i in range(len(num_tokens_by_expert)):
        total_num_tokens += num_tokens_by_expert[i]

    var a_size = total_num_tokens * K
    var b_size = num_experts * N * (K // 2)
    var b_scales_size = num_experts * N * (K // 16)
    var c_size = total_num_tokens * N

    var a_host_ptr = List(length=a_size, fill=Scalar[a_type](0))
    var b_host_ptr = List(length=b_size, fill=UInt8(0))
    var b_scales_host_ptr = List(
        length=b_scales_size, fill=Scalar[.float8_e4m3fn](0)
    )
    var expert_scales_host_ptr = List(
        length=num_experts,
        fill_with=lambda (e: Int) -> Float32: (
            Float32(1.0) + Float32(e) * Float32(0.25)
        ),
    )
    var c_host_ptr = List(length=c_size, fill=Scalar[c_type](0))
    var c_ref_host_ptr = List(length=c_size, fill=Scalar[c_type](0))
    var a_offsets_host_ptr = List(length=num_active_experts + 1, fill=UInt32(0))
    var expert_ids_host_ptr = List(length=num_active_experts, fill=Int32(0))

    var a_host = TileTensor(a_host_ptr, row_major(total_num_tokens, Idx[K]))
    var b_host = TileTensor(b_host_ptr, row_major[num_experts, N, K // 2]())
    var b_scales_host = TileTensor(
        b_scales_host_ptr, row_major[num_experts, N, K // 16]()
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
    # Every 4-bit code appears, in both nibble positions, with a
    # row-dependent shift so experts, columns and K blocks differ. `random`
    # cannot fill this: it samples floats in [0, 1) and truncates to uint8,
    # which leaves every byte zero.
    for e in range(num_experts):
        for n in range(N):
            for kk in range(K // 2):
                var low = UInt8((kk * 2 + n) % 16)
                var high = UInt8((kk * 2 + 1 + e * 3) % 16)
                b_host[e, n, kk] = _pack_fp4_pair(low, high)
    for e in range(num_experts):
        for n in range(N):
            for g in range(K // 16):
                b_scales_host[e, n, g] = Scalar[.float8_e4m3fn](
                    _block_scale_value(e + n + g)
                )

    # Reference: group of a row decides the expert, which owns the weights.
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
                    var byte = Int(b_host[expert, n, k // 2])
                    var weight = _decode_nibble(
                        UInt8(byte), high=(k % 2) == 1
                    ) * _block_scale_value(expert + n + Int(k // 16))
                    accum += Float32(a_host[m, k]) * weight
                c_ref_host[m, n] = Scalar[c_type](
                    accum * expert_scales_host_ptr[expert]
                )

    var a_dev_buffer = ctx.enqueue_create_buffer[a_type](a_size)
    var b_dev_buffer = ctx.enqueue_create_buffer[.uint8](b_size)
    var b_scales_dev_buffer = ctx.enqueue_create_buffer[.float8_e4m3fn](
        b_scales_size
    )
    var expert_scales_dev_buffer = ctx.enqueue_create_buffer[.float32](
        num_experts
    )
    var c_dev_buffer = ctx.enqueue_create_buffer[c_type](c_size)
    var a_offsets_dev_buffer = ctx.enqueue_create_buffer[.uint32](
        num_active_experts + 1
    )
    var expert_ids_dev_buffer = ctx.enqueue_create_buffer[.int32](
        num_active_experts
    )

    var a_dev = TileTensor(a_dev_buffer, row_major(total_num_tokens, K))
    var b_dev = TileTensor(b_dev_buffer, row_major[num_experts, N, K // 2]())
    var b_scales_dev = TileTensor(
        b_scales_dev_buffer, row_major[num_experts, N, K // 16]()
    )
    var expert_scales_dev = TileTensor(
        expert_scales_dev_buffer, row_major(num_experts)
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
    ctx.enqueue_copy(expert_scales_dev_buffer, expert_scales_host_ptr)
    ctx.enqueue_copy(a_offsets_dev_buffer, a_offsets_host_ptr)
    ctx.enqueue_copy(expert_ids_dev_buffer, expert_ids_host_ptr)

    grouped_matmul_nvfp4(
        c_dev,
        a_dev,
        b_dev,
        b_scales_dev,
        a_offsets_dev,
        expert_ids_dev,
        expert_scales_dev,
        num_active_experts,
        ctx,
    )

    ctx.enqueue_copy(c_host_ptr, c_dev_buffer)
    ctx.synchronize()
    _ = a_host_ptr^
    _ = b_host_ptr^
    _ = b_scales_host_ptr^
    _ = expert_scales_host_ptr^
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

    print("✓ Grouped NVFP4 matmul matches the scalar reference")


def main() raises:
    with DeviceContext() as ctx:
        # The decode kernel's shape: a few rows a group.
        test_grouped_matmul_nvfp4[num_experts=8, expert_shape=(256, 512)](
            expert_ids=[2, 0, 4, 6], num_tokens_by_expert=[3, 1, 2, 4], ctx=ctx
        )

        # An inactive slot (id -1) must come out as zeros.
        test_grouped_matmul_nvfp4[num_experts=8, expert_shape=(256, 512)](
            expert_ids=[1, -1, 2, 3], num_tokens_by_expert=[2, 3, 1, 6], ctx=ctx
        )

        # A ragged N and K, with a group only one row tall.
        test_grouped_matmul_nvfp4[num_experts=4, expert_shape=(200, 384)](
            expert_ids=[3, 1, 0, 2], num_tokens_by_expert=[1, 2, 7, 1], ctx=ctx
        )

        # Groups taller than the decode kernel covers, which routes to the
        # prefill kernel's row-block passes.
        test_grouped_matmul_nvfp4[num_experts=8, expert_shape=(128, 256)](
            expert_ids=[0, 5], num_tokens_by_expert=[12, 9], ctx=ctx
        )

        # Prefill passes: 40 rows is a whole number of row blocks, 20 leaves a
        # partial one, and N leaves a partial weight tile.
        test_grouped_matmul_nvfp4[num_experts=8, expert_shape=(86, 384)](
            expert_ids=[7, 2], num_tokens_by_expert=[40, 20], ctx=ctx
        )

        print()
        print("All grouped NVFP4 tests passed.")
