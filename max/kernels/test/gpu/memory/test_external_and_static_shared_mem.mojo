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
from std.sys.info import align_of

from max.gpu.host import DeviceContext, GridBlockLaunchConfig
from max.gpu import thread_idx
from max.gpu.memory import external_memory
from max.gpu.sync import barrier
from std.testing import assert_equal


def test_external_shared_mem(ctx: DeviceContext) raises:
    def dynamic_smem_kernel[
        data_origin: MutOrigin
    ](data: MutPointer[Float32, data_origin]):
        @__address_space(.shared)
        var sram_storage = Array[Float32, 16](uninitialized=True)
        var sram = sram_storage.unsafe_ptr()
        var dynamic_sram = external_memory[
            Float32,
            address_space=.shared,
            alignment=align_of[Float32](),
        ]()
        dynamic_sram.unsafe_offset(thread_idx.x)[] = Float32(thread_idx.x)
        sram.unsafe_offset(thread_idx.x)[] = Float32(thread_idx.x)
        barrier()
        data.unsafe_offset(thread_idx.x)[] = (
            dynamic_sram.unsafe_offset(thread_idx.x)[]
            + sram.unsafe_offset(thread_idx.x)[]
        )

    var res_host_ptr = List(length=16, fill=Float32(0))
    var res_device = ctx.enqueue_create_buffer[.float32](16)

    ctx.enqueue_copy(res_device, res_host_ptr)

    comptime kernel_func = dynamic_smem_kernel[origin_of(res_device)]
    ctx.enqueue_function[kernel_func](
        res_device,
        execution_config=GridBlockLaunchConfig(
            grid_dim=1, block_dim=16, shared_mem_bytes=24960
        ),
    )

    ctx.enqueue_copy(res_host_ptr, res_device)
    ctx.synchronize()

    for i in range(16):
        assert_equal(res_host_ptr[i], Float32(2 * i))

    _ = res_device


# Above CUDA's 48 KB default cap on dynamic shared memory.
comptime LARGE_SMEM_BYTES = 64 * 1024


def large_dynamic_smem_kernel(
    data: MutPointer[Float32, MutUnsafeUntrackedOrigin]
):
    comptime last = LARGE_SMEM_BYTES // size_of[Float32]() - 16
    var dynamic_sram = external_memory[
        Float32,
        address_space=.shared,
        alignment=align_of[Float32](),
    ]()
    dynamic_sram.unsafe_offset(thread_idx.x)[] = Float32(thread_idx.x)
    dynamic_sram.unsafe_offset(last + thread_idx.x)[] = Float32(thread_idx.x)
    barrier()
    data.unsafe_offset(thread_idx.x)[] = (
        dynamic_sram.unsafe_offset(thread_idx.x)[]
        + dynamic_sram.unsafe_offset(last + thread_idx.x)[]
    )


def test_external_shared_mem_above_default_limit(ctx: DeviceContext) raises:
    # Before sm_70, no NVIDIA block can opt in above 48 KB of shared memory.
    comptime info = DeviceContext[].default_device_info
    comptime if (
        info.shared_memory_per_multiprocessor <= LARGE_SMEM_BYTES
        or (info.api == "cuda" and info.compute < 7.0)
    ):
        print(
            (
                "skipping test_external_shared_mem_above_default_limit: a"
                " block on this device cannot use"
            ),
            LARGE_SMEM_BYTES,
            "bytes",
        )
    else:
        var res_device = ctx.enqueue_create_buffer[.float32](16)
        res_device.enqueue_fill(0)
        var config = GridBlockLaunchConfig(
            grid_dim=1, block_dim=16, shared_mem_bytes=LARGE_SMEM_BYTES
        )

        ctx.enqueue_function[large_dynamic_smem_kernel](
            res_device,
            execution_config=config,
        )

        var res_host_ptr = List(length=16, fill=Float32(0))
        ctx.enqueue_copy(res_host_ptr, res_device)
        ctx.synchronize()
        for i in range(16):
            assert_equal(res_host_ptr[i], Float32(2 * i))


def main() raises:
    with DeviceContext() as ctx:
        test_external_shared_mem(ctx)
        test_external_shared_mem_above_default_limit(ctx)
