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
# REQUIRES: NVIDIA-GPU

# RUN: %mojo-build %s -o %t
# RUN: %mpirun-gpu-per-process %t

import std.time
from std.io.io import _printf
from std.math import sqrt
from std.random import randint, randn, seed
from std.sys import argv, size_of

from max.gpu.host import DeviceBuffer, DeviceContext, GPUExecutionConfiguration
from layout import Coord, TileTensor, Idx
from layout.layout import row_major
from std.memory import Pointer
from shmem import *
from shmem.ep_comm import (
    EP_NO_INPUT_SCALES,
    EP_NO_ROUTER_WEIGHTS,
    BF16TokenFormat,
    EPLocalSyncCounters,
    combine_wait_kernel,
    combine_async_kernel,
    NullExpertLoad,
    dispatch_wait_kernel,
    dispatch_async_kernel,
)
from std.testing import assert_equal


def is_benchmark() -> Bool:
    for arg in argv():
        if arg == "--benchmark":
            return True
    return False


def is_pressure_test() -> Bool:
    for arg in argv():
        if arg == "--pressure-test":
            return True
    return False


@inline(.always)
def welford_update(
    mut mean: Float64, mut m2: Float64, count: Int, new_value: Float64
):
    var delta: Float64
    var delta2: Float64
    delta = new_value - mean
    mean += delta / Float64(count)
    delta2 = new_value - mean
    m2 += delta * delta2


def legalize_topk_ids[
    n_experts: Int, top_k: Int
](topk_ids: Pointer[mut=True, Int32, _], n_tokens: Int):
    for tok_id in range(n_tokens):
        var topk_ids_for_token = topk_ids.unsafe_offset(tok_id * top_k)

        # The top-k ids for a token should be unique. If not, we will assign a
        # random id to the duplicate id.
        def is_duplicate() {imm} -> Int:
            for i in range(top_k):
                for j in range(i + 1, top_k):
                    if (
                        topk_ids_for_token.unsafe_offset(i)[]
                        == topk_ids_for_token.unsafe_offset(j)[]
                    ):
                        return i
            return -1

        var duplicate_idx = is_duplicate()
        while duplicate_idx != -1:
            randint(
                topk_ids_for_token.unsafe_offset(duplicate_idx),
                1,
                0,
                n_experts - 1,
            )
            duplicate_idx = is_duplicate()


def test_combine[
    hidden_size: Int,
    top_k: Int,
    n_experts: Int,
    n_ranks: Int,
    n_tokens_per_rank: Int,
](ctx: DeviceContext[], my_rank: Int) raises:
    comptime input_type = DType.bfloat16
    comptime n_local_experts = n_experts // n_ranks
    comptime max_recv_num_tokens = n_experts * n_tokens_per_rank

    comptime output_tt_layout = row_major(
        (Idx[max_recv_num_tokens], Idx[hidden_size])
    )
    comptime token_fmt_type = BF16TokenFormat[
        output_layout=type_of(output_tt_layout), hidden_size, top_k
    ]
    comptime msg_bytes = token_fmt_type.msg_size()
    comptime combine_msg_bytes = size_of[input_type]() * hidden_size

    if my_rank == 0:
        print(
            t"Running ep_combine test: input_type: {input_type} hidden_size:"
            t" {hidden_size} top_k: {top_k} n_experts: {n_experts} n_ranks:"
            t" {n_ranks} n_tokens_per_rank: {n_tokens_per_rank}"
        )

    var send_buf = shmem_malloc[.uint8](top_k * n_tokens_per_rank * msg_bytes)
    var recv_buf = shmem_malloc[.uint8](
        n_local_experts * n_ranks * n_tokens_per_rank * msg_bytes
    )
    var recv_count = shmem_malloc[.uint64](n_local_experts * n_ranks)
    var recv_count_buf = DeviceBuffer(
        ctx, recv_count, n_local_experts * n_ranks, owning=False
    )
    var atomic_counter = ctx.enqueue_create_buffer[.int32](
        EPLocalSyncCounters[n_experts].total_size()
    )

    ctx.enqueue_memset(recv_count_buf, UInt64.max_finite)
    ctx.enqueue_memset(atomic_counter, Int32(0))

    var host_topk_ids = List(length=n_tokens_per_rank * top_k, fill=Int32(0))
    var host_input_tokens = List(
        length=n_tokens_per_rank * hidden_size, fill=Scalar[input_type](0)
    )

    var device_topk_buf = ctx.enqueue_create_buffer[.int32](
        n_tokens_per_rank * top_k
    )
    var device_input_buf = ctx.enqueue_create_buffer[input_type](
        n_tokens_per_rank * hidden_size
    )
    var device_output_buf = ctx.enqueue_create_buffer[input_type](
        n_tokens_per_rank * n_ranks * n_local_experts * hidden_size
    )
    var device_row_offsets_buf = ctx.enqueue_create_buffer[.uint32](
        n_local_experts + 1
    )
    var device_expert_ids_buf = ctx.enqueue_create_buffer[.int32](
        n_local_experts
    )
    var device_src_token_info_buf = ctx.enqueue_create_buffer[.int32](
        n_tokens_per_rank * n_ranks * n_local_experts * 2
    )

    var device_output_2_buf = ctx.enqueue_create_buffer[input_type](
        n_tokens_per_rank * top_k * hidden_size
    )

    var topk_ids_tensor = TileTensor(
        device_topk_buf, row_major(n_tokens_per_rank, Idx[top_k])
    ).as_imm()
    var input_tokens_tensor = TileTensor(
        device_input_buf,
        row_major(n_tokens_per_rank, Idx[hidden_size]),
    ).as_imm()
    var output_tensor = TileTensor(
        device_output_buf,
        row_major(Idx[max_recv_num_tokens], Idx[hidden_size]),
    )
    var row_offsets_tensor = TileTensor(
        device_row_offsets_buf, row_major[n_local_experts + 1]()
    )
    var expert_ids_tensor = TileTensor(
        device_expert_ids_buf, row_major[n_local_experts]()
    )
    var src_token_info_tensor = TileTensor(
        device_src_token_info_buf,
        row_major(Idx[max_recv_num_tokens], Idx[2]),
    )
    var output_2_tensor = TileTensor(
        device_output_2_buf,
        row_major(n_tokens_per_rank, Idx[top_k], Idx[hidden_size]),
    )

    var format_handler = token_fmt_type(output_tensor)

    comptime hw_info = ctx.default_device_info

    comptime dispatch_async = dispatch_async_kernel[
        input_type,
        hw_info.max_thread_block_size,
        input_tokens_tensor.LayoutType,
        topk_ids_tensor.LayoutType,
        hw_info.sm_count,
        n_experts,
        n_ranks,
        n_tokens_per_rank,
        1,  # p2p_world_size
        token_fmt_type,
        InputScalesFnType=type_of(EP_NO_INPUT_SCALES),
    ]
    var func = ctx.compile_function[dispatch_async]()
    shmem_module_init(func)

    comptime dispatch_wait = dispatch_wait_kernel[
        hw_info.max_thread_block_size,
        row_offsets_tensor.LayoutType,
        expert_ids_tensor.LayoutType,
        src_token_info_tensor.LayoutType,
        hw_info.sm_count,
        n_experts,
        n_ranks,
        n_tokens_per_rank,
        type_of(format_handler),
    ]
    var func_dispatch_wait = ctx.compile_function[dispatch_wait]()

    comptime combine_async = combine_async_kernel[
        input_type,
        hw_info.max_thread_block_size,
        output_tensor.LayoutType,
        src_token_info_tensor.LayoutType,
        hw_info.sm_count,
        top_k,
        n_experts,
        n_ranks,
        combine_msg_bytes,
        n_tokens_per_rank,
        1,  # p2p_world_size
    ]
    var func_combine_async = ctx.compile_function[combine_async]()
    shmem_module_init(func_combine_async)

    @inline(.always)
    def store_output_2[
        dtype: DType, width: SIMDLength, *, alignment: Int = 1
    ](coords: Coord, val: SIMD[dtype, width]) {var output_2_tensor}:
        output_2_tensor.store[
            width=width, alignment=alignment * size_of[dtype]()
        ](coords, rebind[SIMD[input_type, width]](val))

    comptime combine_wait = combine_wait_kernel[
        input_type,
        hw_info.max_thread_block_size,
        hw_info.sm_count,
        top_k,
        n_experts,
        n_ranks,
        combine_msg_bytes,
        n_tokens_per_rank,
        type_of(store_output_2),
        type_of(EP_NO_ROUTER_WEIGHTS),
        has_router_weights=False,
    ]
    var func_combine_async_wait = ctx.compile_function[combine_wait]()

    var num_iters: Int = 100 if is_benchmark() or is_pressure_test() else 3
    var combine_async_stat_m: Float64 = 0
    var combine_async_stat_m2: Float64 = 0
    var combine_wait_stat_m: Float64 = 0
    var combine_wait_stat_m2: Float64 = 0
    var e2e_stat_m: Float64 = 0
    var e2e_stat_m2: Float64 = 0

    @inline(.always)
    def run_full_dispatch(
        ctx: DeviceContext[],
    ) raises {var atomic_counter, imm}:
        # the recv_buf ptrs and recv_count ptrs need to be passed in a InlinedArray
        var recv_buf_ptrs: Array[
            Pointer[UInt8, MutUnsafeUntrackedOrigin], 1
        ] = [recv_buf]
        var recv_count_ptrs: Array[
            Pointer[UInt64, MutUnsafeUntrackedOrigin], 1
        ] = [recv_count]

        func._call_with_pack_checked(
            ctx,
            input_tokens_tensor,
            topk_ids_tensor,
            send_buf,
            recv_buf_ptrs,
            recv_count_ptrs,
            EPLocalSyncCounters[n_experts](atomic_counter),
            Int32(my_rank),
            host_args=(EP_NO_INPUT_SCALES,),
            config=GPUExecutionConfiguration(
                grid_dim=hw_info.sm_count,
                block_dim=hw_info.max_thread_block_size,
            ),
        )
        ctx.enqueue_function(
            func_dispatch_wait,
            format_handler,
            row_offsets_tensor,
            expert_ids_tensor,
            src_token_info_tensor,
            recv_buf,
            recv_count,
            EPLocalSyncCounters[n_experts](atomic_counter),
            Int32(my_rank),
            NullExpertLoad(),
            grid_dim=hw_info.sm_count,
            block_dim=hw_info.max_thread_block_size,
        )
        shmem_barrier_all_on_stream(ctx.stream())

    @inline(.always)
    def run_combine_async(
        ctx: DeviceContext[],
    ) raises {var atomic_counter, imm}:
        # the recv_buf ptrs and recv_count ptrs need to be passed in a InlinedArray
        var combine_recv_buf_ptrs: Array[
            Pointer[UInt8, MutUnsafeUntrackedOrigin], 1
        ] = [send_buf]
        var combine_recv_count_ptrs: Array[
            Pointer[UInt64, MutUnsafeUntrackedOrigin], 1
        ] = [recv_count]

        ctx.enqueue_function(
            func_combine_async,
            output_tensor.as_imm(),
            src_token_info_tensor.as_imm(),
            recv_buf,
            combine_recv_buf_ptrs,
            combine_recv_count_ptrs,
            EPLocalSyncCounters[n_experts](atomic_counter),
            Int32(my_rank),
            grid_dim=hw_info.sm_count,
            block_dim=hw_info.max_thread_block_size,
        )

    @inline(.always)
    def run_combine_async_wait(
        ctx: DeviceContext[],
    ) raises {var atomic_counter, imm}:
        func_combine_async_wait._call_with_pack_checked(
            ctx,
            Int32(n_tokens_per_rank),
            send_buf,
            recv_count,
            EPLocalSyncCounters[n_experts](atomic_counter),
            Int32(my_rank),
            host_args=(store_output_2, EP_NO_ROUTER_WEIGHTS),
            config=GPUExecutionConfiguration(
                grid_dim=hw_info.sm_count,
                block_dim=hw_info.max_thread_block_size,
            ),
        )

    @inline(.always)
    def run_e2e(ctx: DeviceContext[]) raises {imm}:
        run_combine_async(ctx)
        run_combine_async_wait(ctx)

    for i in range(num_iters):
        # Initialize the topk ids and input tokens using fixed seed,
        # so that we can reproduce the results later on other ranks.
        seed(Int(my_rank) + i * n_ranks)
        randint(host_topk_ids, 0, n_experts - 1)
        legalize_topk_ids[n_experts, top_k](
            host_topk_ids.unsafe_ptr(), n_tokens_per_rank
        )

        seed(Int(my_rank) + i * n_ranks)
        randn(host_input_tokens)

        ctx.enqueue_copy(device_topk_buf, host_topk_ids)
        ctx.enqueue_copy(device_input_buf, host_input_tokens)

        # warm-up
        shmem_barrier_all_on_stream(ctx.stream())
        run_full_dispatch(ctx)
        run_e2e(ctx)

        shmem_barrier_all_on_stream(ctx.stream())

        var new_value: Float64

        # First, bench kernel overhead
        run_full_dispatch(ctx)
        new_value = Float64(ctx.execution_time(run_combine_async, 1)) * 1e-3
        welford_update(
            combine_async_stat_m, combine_async_stat_m2, i + 1, new_value
        )

        # sleep 10 ms to make sure transfer is finished
        std.time.sleep(1e-2)

        new_value = (
            Float64(ctx.execution_time(run_combine_async_wait, 1)) * 1e-3
        )
        welford_update(
            combine_wait_stat_m, combine_wait_stat_m2, i + 1, new_value
        )

        # run one more time to measure bandwidth
        shmem_barrier_all_on_stream(ctx.stream())
        run_full_dispatch(ctx)
        new_value = Float64(ctx.execution_time(run_e2e, 1)) * 1e-3
        welford_update(e2e_stat_m, e2e_stat_m2, i + 1, new_value)
        # this time we do the clean up after we verify the results

        if not is_benchmark():
            var host_output_2 = List(
                length=n_tokens_per_rank * top_k * hidden_size,
                fill=Scalar[input_type](0),
            )
            ctx.enqueue_copy(host_output_2, device_output_2_buf)

            ctx.synchronize()

            # Check the results
            for token_idx in range(n_tokens_per_rank):
                var ref_token = host_input_tokens.unsafe_ptr().unsafe_offset(
                    token_idx * hidden_size
                )
                for topk_idx in range(top_k):
                    var received_token = (
                        host_output_2.unsafe_ptr()
                        .unsafe_offset(token_idx * top_k * hidden_size)
                        .unsafe_offset(topk_idx * hidden_size)
                    )
                    for i in range(hidden_size):
                        assert_equal(
                            received_token.unsafe_offset(i)[],
                            ref_token.unsafe_offset(i)[],
                            String(token_idx)
                            + ", "
                            + String(topk_idx)
                            + ", "
                            + String(i),
                        )

    _printf[
        "Rank #%d:  combine_async latency: %4.2fus ± %1.2fus  combine_wait"
        " latency: %4.2fus ± %1.2fus  E2E latency: %4.2fus ± %1.2fus\n"
    ](
        my_rank,
        combine_async_stat_m,
        sqrt(combine_async_stat_m2 / Float64(num_iters)),
        combine_wait_stat_m,
        sqrt(combine_wait_stat_m2 / Float64(num_iters)),
        e2e_stat_m,
        sqrt(e2e_stat_m2 / Float64(num_iters)),
    )

    shmem_free(send_buf)
    shmem_free(recv_buf)
    shmem_free(recv_count)


def main() raises:
    comptime test_gpu_counts = (8,)

    comptime for gpu_idx in range(len(test_gpu_counts)):
        comptime num_gpus = test_gpu_counts[gpu_idx]
        if DeviceContext.number_of_devices() != num_gpus:
            continue

        with SHMEMContext() as shmem_ctx:
            var mype_node = shmem_team_my_pe(SHMEM_TEAM_NODE)
            test_combine[
                hidden_size=7168,
                top_k=8,
                n_experts=min(num_gpus * 32, 256),
                n_ranks=num_gpus,
                n_tokens_per_rank=128,
            ](shmem_ctx.get_device_context(), Int(mype_node))
