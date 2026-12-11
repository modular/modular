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
from linalg.grouped_gemv import grouped_gemv_decode
from linalg.grouped_matmul import grouped_matmul, naive_grouped_matmul
from std.testing import assert_almost_equal

from std.utils import IndexList
from std.utils.index import Index


def test_grouped_gemv[
    in_type: DType,
    out_type: DType,
    num_experts: Int,
    expert_shape: IndexList[2],
    dispatch_through_entry: Bool = False,
](
    expert_ids: List[Int],
    num_tokens_by_expert: List[Int],
    ctx: DeviceContext,
) raises:
    """Compares the grouped decode GEMV against the scalar reference.

    The GEMV covers a group in one launch, so it must agree with a kernel that
    walks each group's rows on its own, at ragged group sizes and at a group
    whose id marks it inactive. With ``dispatch_through_entry`` the call goes
    through ``grouped_matmul``, which covers the dispatch that selects this
    kernel rather than reaching it directly.
    """
    print(
        t"Testing grouped decode GEMV: {len(num_tokens_by_expert)} groups of"
        t" shape {expert_shape} over {num_experts} experts"
    )
    print("tokens:", end="")
    for i in range(len(num_tokens_by_expert)):
        print(num_tokens_by_expert[i], end=" ")
    print("expert ids:", end="")
    for i in range(len(expert_ids)):
        print(expert_ids[i], end=" ")
    print()

    comptime a_type = in_type
    comptime b_type = in_type
    comptime c_type = out_type
    comptime N = expert_shape[0]
    comptime K = expert_shape[1]
    var num_active_experts = len(num_tokens_by_expert)

    var total_num_tokens = 0
    var max_num_tokens_by_expert = 0
    for i in range(len(num_tokens_by_expert)):
        total_num_tokens += num_tokens_by_expert[i]
        max_num_tokens_by_expert = max(
            max_num_tokens_by_expert, num_tokens_by_expert[i]
        )

    var a_size = total_num_tokens * K
    var b_size = num_experts * N * K
    var c_size = total_num_tokens * N

    var a_host_ptr = List(length=a_size, fill=Scalar[a_type](0))
    var b_host_ptr = List(length=b_size, fill=Scalar[b_type](0))
    var c_host_ptr = List(length=c_size, fill=Scalar[c_type](0))
    var c_ref_host_ptr = List(length=c_size, fill=Scalar[c_type](0))
    var a_offsets_host_ptr = List(length=num_active_experts + 1, fill=UInt32(0))
    var expert_ids_host_ptr = List(length=num_active_experts, fill=Int32(0))

    var a_host = TileTensor(
        a_host_ptr,
        row_major(total_num_tokens, Idx[K]),
    )
    var b_host = TileTensor(
        b_host_ptr,
        row_major[num_experts, N, K](),
    )
    var c_host = TileTensor(
        c_host_ptr,
        row_major(total_num_tokens, Idx[N]),
    )
    var c_ref_host = TileTensor(
        c_ref_host_ptr,
        row_major(total_num_tokens, Idx[N]),
    )

    a_offsets_host_ptr[0] = 0
    for i in range(num_active_experts):
        a_offsets_host_ptr[i + 1] = a_offsets_host_ptr[i] + UInt32(
            num_tokens_by_expert[i]
        )
        expert_ids_host_ptr[i] = Int32(expert_ids[i])

    random(a_host)
    random(b_host)

    var a_dev_buffer = ctx.enqueue_create_buffer[a_type](a_size)
    var b_dev_buffer = ctx.enqueue_create_buffer[b_type](b_size)
    var c_dev_buffer = ctx.enqueue_create_buffer[c_type](c_size)
    var c_ref_dev_buffer = ctx.enqueue_create_buffer[c_type](c_size)
    var a_offsets_dev_buffer = ctx.enqueue_create_buffer[.uint32](
        num_active_experts + 1
    )
    var expert_ids_dev_buffer = ctx.enqueue_create_buffer[.int32](
        num_active_experts
    )

    var a_dev = TileTensor(a_dev_buffer, row_major(total_num_tokens, Idx[K]))
    var b_dev = TileTensor(b_dev_buffer, row_major[num_experts, N, K]())
    var c_dev = TileTensor(c_dev_buffer, row_major(total_num_tokens, Idx[N]))
    var c_ref_dev = TileTensor(c_ref_dev_buffer, row_major(total_num_tokens, N))
    var a_offsets_dev = TileTensor(
        a_offsets_dev_buffer, row_major(num_active_experts + 1)
    )
    var expert_ids_dev = TileTensor(
        expert_ids_dev_buffer, row_major(num_active_experts)
    )

    ctx.enqueue_copy(a_dev_buffer, a_host_ptr)
    ctx.enqueue_copy(b_dev_buffer, b_host_ptr)
    ctx.enqueue_copy(a_offsets_dev_buffer, a_offsets_host_ptr)
    ctx.enqueue_copy(expert_ids_dev_buffer, expert_ids_host_ptr)

    naive_grouped_matmul(
        c_ref_dev,
        a_dev,
        b_dev,
        a_offsets_dev,
        expert_ids_dev,
        max_num_tokens_by_expert,
        num_active_experts,
        ctx,
    )

    comptime if dispatch_through_entry:
        grouped_matmul(
            c_dev,
            a_dev,
            b_dev,
            a_offsets_dev,
            expert_ids_dev,
            max_num_tokens_by_expert,
            num_active_experts,
            ctx,
        )
    else:
        grouped_gemv_decode(
            c_dev,
            a_dev,
            b_dev,
            a_offsets_dev,
            expert_ids_dev,
            max_num_tokens_by_expert,
            num_active_experts,
            ctx,
        )

    ctx.enqueue_copy(c_ref_host_ptr, c_ref_dev_buffer)
    ctx.enqueue_copy(c_host_ptr, c_dev_buffer)
    ctx.synchronize()
    _ = a_host_ptr^
    _ = b_host_ptr^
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

    print("✓ Grouped decode GEMV matches the scalar reference")


def main() raises:
    with DeviceContext() as ctx:
        # Decode: one row per group, gaps in the expert ids.
        test_grouped_gemv[
            .bfloat16,
            .bfloat16,
            num_experts=8,
            expert_shape=(256, 512),
        ](expert_ids=[0, 3, 5, 7], num_tokens_by_expert=[1, 1, 1, 1], ctx=ctx)

        # Ragged groups, including an empty one, at the row cap.
        test_grouped_gemv[
            .bfloat16,
            .bfloat16,
            num_experts=8,
            expert_shape=(256, 512),
        ](expert_ids=[2, 0, 4, 6], num_tokens_by_expert=[8, 1, 0, 3], ctx=ctx)

        # An inactive slot (id -1) must come out as zeros.
        test_grouped_gemv[
            .bfloat16,
            .bfloat16,
            num_experts=8,
            expert_shape=(256, 512),
        ](expert_ids=[1, -1, 2, 3], num_tokens_by_expert=[2, 3, 1, 6], ctx=ctx)

        # A ragged N tail: the last tile covers fewer than tile_n columns.
        test_grouped_gemv[
            .bfloat16,
            .bfloat16,
            num_experts=4,
            expert_shape=(200, 384),
        ](expert_ids=[3, 1, 0, 2], num_tokens_by_expert=[5, 2, 7, 1], ctx=ctx)

        # float16 goes through the same kernel.
        test_grouped_gemv[
            .float16,
            .float16,
            num_experts=4,
            expert_shape=(128, 256),
        ](expert_ids=[0, 2], num_tokens_by_expert=[4, 6], ctx=ctx)

        # Consumer Blackwell routes decode-shaped bf16 groups from
        # `grouped_matmul` into this kernel; the cases above reach it directly.
        comptime if (
            ctx.default_device_info.compute >= 12.0
            and ctx.default_device_info.compute < 13.0
        ):
            test_grouped_gemv[
                .bfloat16,
                .bfloat16,
                num_experts=8,
                expert_shape=(256, 512),
                dispatch_through_entry=True,
            ](
                expert_ids=[0, 3, 5, 7],
                num_tokens_by_expert=[1, 1, 1, 1],
                ctx=ctx,
            )
