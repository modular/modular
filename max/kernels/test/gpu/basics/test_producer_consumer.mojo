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

from std.sys import size_of
from std.math.uutils import umod, udivmod

from max.gpu import thread_idx
from max.gpu.sync import barrier
from max.gpu import warp_id as get_warp_id
from max.gpu.host import DeviceContext
from max.gpu.memory import async_copy
from max.gpu.sync import async_copy_arrive
from layout.tma_async import PipelineState, SharedMemBarrier
from layout import TileTensor, row_major
from layout._fillers import random
from std.memory import unsafe_stack_allocation
from std.testing import assert_equal


def producer_consumer_kernel[NUM_THREADS: Int]():
    var warp_id = get_warp_id()
    var mbar = unsafe_stack_allocation[
        1,
        SharedMemBarrier,
        address_space=.shared,
        alignment=8,
    ]()

    if thread_idx.x == 0:
        mbar[].init(Int32(NUM_THREADS))

    barrier()

    if warp_id == 0:
        if thread_idx.x == 0:
            print("Producer thread_idx: ", thread_idx.x, "warp_idx: ", warp_id)

        _ = mbar[].arrive()
    else:
        mbar[].wait(UInt32(mbar[].arrive()))
        if umod(thread_idx.x, 8) == 0:
            print("Consumer thread_idx:", thread_idx.x, "warp_idx: ", warp_id)


def test_producer_consumer_kernel(ctx: DeviceContext) raises:
    comptime kernel = producer_consumer_kernel[64]
    ctx.enqueue_function[kernel](
        grid_dim=(1),
        block_dim=(64),
    )

    # CHECK-DAG: Producer thread_idx:  0 warp_idx:  0
    # CHECK-DAG: Consumer thread_idx: 32 warp_idx:  1
    # CHECK-DAG: Consumer thread_idx: 40 warp_idx:  1
    # CHECK-DAG: Consumer thread_idx: 48 warp_idx:  1
    # CHECK-DAG: Consumer thread_idx: 56 warp_idx:  1


def producer_consumer_pipeline_kernel[Q_SIZE: Int](num_iters: Int):
    var k_tile_iters = num_iters

    var producer_mbar = unsafe_stack_allocation[
        Q_SIZE,
        SharedMemBarrier,
        address_space=.shared,
        alignment=8,
    ]()
    var consumer_mbar = unsafe_stack_allocation[
        Q_SIZE,
        SharedMemBarrier,
        address_space=.shared,
        alignment=8,
    ]()

    comptime for i in range(Q_SIZE):
        if thread_idx.x == 0:
            producer_mbar.unsafe_offset(i)[].init(1)
            consumer_mbar.unsafe_offset(i)[].init(128)

    barrier()

    var k_tile = 0

    comptime for i in range(Q_SIZE):
        if thread_idx.x == 0:
            # pretend to load into smem tile
            print("prefetch: ", i)
            _ = producer_mbar.unsafe_offset(i)[].arrive()
        k_tile += 1
        k_tile_iters -= 1

    var write_state = PipelineState[Q_SIZE]()
    var read_state = PipelineState[Q_SIZE]()

    # producer-consumer loop
    while k_tile_iters > -Q_SIZE:
        var read_idx = read_state.index()
        producer_mbar.unsafe_offset(read_idx)[].wait(read_state.phase())

        if thread_idx.x == 0:
            print("consuming: ", read_idx)
        # pretend to do wgmma
        _ = consumer_mbar.unsafe_offset(read_idx)[].arrive()
        read_state.step()

        if thread_idx.x == 0:
            var write_idx = write_state.index()
            consumer_mbar.unsafe_offset(write_idx)[].wait(write_state.phase())
            print("producing: ", write_idx)
            # pretend to copy into smem tile
            _ = producer_mbar.unsafe_offset(write_idx)[].arrive()
            write_state.step()
        k_tile += 1
        k_tile_iters -= 1


def test_producer_consumer_pipeline_kernel(ctx: DeviceContext) raises:
    comptime kernel = producer_consumer_pipeline_kernel[4]
    ctx.enqueue_function[kernel](
        4,
        grid_dim=(1),
        block_dim=(128),
    )

    # CHECK: prefetch:  0
    # CHECK: prefetch:  1
    # CHECK: prefetch:  2
    # CHECK: prefetch:  3
    # CHECK: consuming:  0
    # CHECK: producing:  0
    # CHECK: consuming:  1
    # CHECK: producing:  1
    # CHECK: consuming:  2
    # CHECK: producing:  2
    # CHECK: consuming:  3
    # CHECK: producing:  3


def cpaysnc_producer_consumer_pipeline_kernel[
    num_stages: Int,
    src_origin: ImmOrigin,
    dst_origin: MutOrigin,
](src: Span[Float32, src_origin], dst: Span[Float32, dst_origin],):
    comptime size_per_copy = 16 // size_of[DType.float32]()
    comptime size_per_stage = size_per_copy * 128

    var warpgroup_idx, warpgroup_tid = udivmod(thread_idx.x, 128)

    var smem = unsafe_stack_allocation[
        size_per_stage * num_stages,
        DType.float32,
        alignment=16,
        address_space=.shared,
    ]()

    # Initialize smem buffer
    if warpgroup_idx == 0:
        for i in range(num_stages):
            var offset = i * size_per_stage + thread_idx.x * size_per_copy

            comptime for j in range(size_per_copy):
                smem.unsafe_offset(offset + j)[] = -1000.0

    barrier()

    var produced_mbar = unsafe_stack_allocation[
        num_stages,
        SharedMemBarrier,
        address_space=.shared,
        alignment=8,
    ]()
    var consumed_mbar = unsafe_stack_allocation[
        num_stages,
        SharedMemBarrier,
        address_space=.shared,
        alignment=8,
    ]()

    comptime for i in range(num_stages):
        if thread_idx.x == 0:
            produced_mbar.unsafe_offset(i)[].init(128)
            consumed_mbar.unsafe_offset(i)[].init(128)

    # Ensure all threads see initialized barriers.
    barrier()

    # producer group
    if warpgroup_idx == 0:
        for i in range(num_stages):
            var offset = i * size_per_stage + thread_idx.x * size_per_copy
            async_copy[16](
                src.unsafe_ptr()
                .unsafe_offset(offset)
                .unsafe_address_space_cast[.global](),
                smem.unsafe_offset(offset),
            )
            async_copy_arrive(produced_mbar.unsafe_offset(i)[].unsafe_ptr())
            _ = produced_mbar.unsafe_offset(i)[].arrive()

    # consumer group, add stage index to buffer and write back.
    else:
        var read_pipeline_states = PipelineState[num_stages]()

        for i in range(num_stages):
            produced_mbar.unsafe_offset(i)[].wait(read_pipeline_states.phase())

            var offset = i * size_per_stage + warpgroup_tid * size_per_copy

            comptime for j in range(size_per_copy):
                smem.unsafe_offset(offset + j)[] += Float32(i)

            read_pipeline_states.step()

        # write back to global memory.
        for i in range(num_stages):
            var offset = i * size_per_stage + warpgroup_tid * size_per_copy

            comptime for j in range(size_per_copy):
                dst[offset + j] = smem.unsafe_offset(offset + j)[]


def test_cpasync_producer_consumer_pipeline[
    num_stages: Int
](ctx: DeviceContext) raises:
    comptime size_per_stage = 128 * (16 // size_of[DType.float32]())
    comptime size = num_stages * size_per_stage
    var src_device_buffer = ctx.enqueue_create_buffer[.float32](size)
    with src_device_buffer.map_to_host() as src_host_buffer:
        random(TileTensor(src_host_buffer, row_major[size]()))

    var dst_device_buffer = ctx.enqueue_create_buffer[.float32](size)

    var src_span = Span[Float32](
        unsafe_ptr=src_device_buffer.unsafe_ptr(), length=size
    ).as_imm()
    var dst_span = Span[Float32](
        unsafe_ptr=dst_device_buffer.unsafe_ptr(), length=size
    )
    comptime kernel = cpaysnc_producer_consumer_pipeline_kernel[
        num_stages, type_of(src_span).origin, type_of(dst_span).origin
    ]
    ctx.enqueue_function[kernel](
        src_span,
        dst_span,
        grid_dim=(1),
        block_dim=(256),
    )
    ctx.synchronize()

    # src = src_host.tensor
    # dst = dst_host.tensor
    with src_device_buffer.map_to_host() as src:
        with dst_device_buffer.map_to_host() as dst:
            for i in range(num_stages):
                for j in range(size_per_stage):
                    var idx = i * size_per_stage + j
                    if src[idx] + Float32(i) != dst[idx]:
                        print(idx, src[idx], dst[idx])
                        return
                    assert_equal(src[idx] + Float32(i), dst[idx])


def main() raises:
    with DeviceContext() as ctx:
        test_producer_consumer_kernel(ctx)
        test_producer_consumer_pipeline_kernel(ctx)
        test_cpasync_producer_consumer_pipeline[2](ctx)
