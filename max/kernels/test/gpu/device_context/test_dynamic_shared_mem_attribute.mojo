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

from max._plugin.cuda import _oversized_shared_memory_per_block
from max._plugin.cuda.targets import B200, Rubin
from max.gpu import thread_idx
from max.gpu.host import (
    DeviceContext,
    FuncAttribute,
    LaunchAttribute,
    LaunchAttributeID,
    SharedMemoryMode,
)
from max.gpu.memory import external_memory
from max.gpu.sync import barrier
from std.sys import size_of
from std.testing import TestSuite, assert_equal, assert_raises

comptime BLOCK = 32
comptime KB = 1024


comptime STATIC_SMEM_BYTES = 20 * KB
comptime STATIC_WORDS = STATIC_SMEM_BYTES // size_of[Float32]()


def test_explicit_attribute_on_any_backend() raises:
    # HAL's Metal and HIP plugins reject this attribute.
    def dynamic_only_kernel[
        data_origin: MutOrigin
    ](data: MutPointer[Float32, data_origin]):
        var dynamic_smem = external_memory[
            Float32, address_space=.shared, alignment=4
        ]()
        var t = thread_idx.x
        dynamic_smem.unsafe_offset(t)[] = Float32(t)
        barrier()
        data.unsafe_offset(t)[] = dynamic_smem.unsafe_offset(BLOCK - 1 - t)[]

    with DeviceContext() as ctx:
        var out = ctx.enqueue_create_buffer[.float32](BLOCK)
        ctx.enqueue_function[dynamic_only_kernel[origin_of(out)]](
            out,
            grid_dim=1,
            block_dim=BLOCK,
            shared_mem_bytes=8 * KB,
            func_attribute=FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(8 * KB),
        )
        with out.map_to_host() as host:
            for t in range(BLOCK):
                assert_equal(host[t], Float32(BLOCK - 1 - t))


def test_static_counts_toward_default_cap() raises:
    # 40KB is under 48KB, but CUDA's default cap shrinks by the static 20KB.
    def static_and_dynamic_kernel[
        data_origin: MutOrigin
    ](data: MutPointer[Float32, data_origin]):
        @__address_space(.shared)
        var static_smem_storage = Array[Float32, STATIC_WORDS](
            uninitialized=True
        )
        var static_smem = static_smem_storage.unsafe_ptr()
        var dynamic_smem = external_memory[
            Float32, address_space=.shared, alignment=4
        ]()
        var t = thread_idx.x
        # Use every static word so the compiler keeps the allocation.
        for i in range(t, STATIC_WORDS, BLOCK):
            static_smem.unsafe_offset(i)[] = Float32(i)
        dynamic_smem.unsafe_offset(t)[] = Float32(t)
        barrier()
        data.unsafe_offset(t)[] = (
            static_smem.unsafe_offset(STATIC_WORDS - 1 - t)[]
            + dynamic_smem.unsafe_offset(t)[]
        )

    with DeviceContext() as ctx:
        if ctx.api() != "cuda":
            return
        var out = ctx.enqueue_create_buffer[.float32](BLOCK)
        ctx.enqueue_function[static_and_dynamic_kernel[origin_of(out)]](
            out,
            grid_dim=1,
            block_dim=BLOCK,
            shared_mem_bytes=40 * KB,
        )
        with out.map_to_host() as host:
            for t in range(BLOCK):
                assert_equal(
                    host[t], Float32(STATIC_WORDS - 1 - t) + Float32(t)
                )


def test_shared_memory_mode_attribute() raises:
    # `CUsharedMemoryMode` values from `cuda.h`, zero-padded to 64 bytes.
    var modes: List[SharedMemoryMode] = [
        .default,
        .allow_oversized,
        .prefer_oversized,
    ]
    var cu_shared_memory_modes: List[UInt8] = [0, 3, 4]
    for i in range(len(modes)):
        var attr = LaunchAttribute.from_shared_memory_mode(modes[i])
        assert_equal(attr.id, LaunchAttributeID(18))
        assert_equal(attr.value._storage[0], cu_shared_memory_modes[i])
        for b in range(1, 64):
            assert_equal(attr.value._storage[b], 0)


def test_oversized_limit() raises:
    assert_equal(_oversized_shared_memory_per_block[Rubin](), 327 * KB)
    assert_equal(_oversized_shared_memory_per_block[B200](), 0)


def test_oversized_mode() raises:
    def fill_and_check_kernel[
        words: Int, bad_origin: MutOrigin
    ](bad_words: MutPointer[UInt32, bad_origin]):
        var smem = external_memory[UInt32, address_space=.shared, alignment=4]()
        var t = thread_idx.x
        for i in range(t, words, BLOCK):
            smem.unsafe_offset(i)[] = UInt32(i) ^ 0xA5A5A5A5
        barrier()
        # Each thread reads words that another thread wrote.
        var bad = UInt32(0)
        for i in range(BLOCK - 1 - t, words, BLOCK):
            if smem.unsafe_offset(i)[] != UInt32(i) ^ 0xA5A5A5A5:
                bad += 1
        bad_words.unsafe_offset(t)[] = bad

    with DeviceContext() as ctx:
        comptime smem_bytes = _oversized_shared_memory_per_block[ctx.target]()
        comptime if smem_bytes > 0:
            comptime words = smem_bytes // size_of[UInt32]()
            var out = ctx.enqueue_create_buffer[.uint32](BLOCK)
            ctx.enqueue_function[fill_and_check_kernel[words, origin_of(out)]](
                out,
                grid_dim=1,
                block_dim=BLOCK,
                shared_mem_bytes=smem_bytes,
                attributes=[
                    LaunchAttribute.from_shared_memory_mode(
                        SharedMemoryMode.allow_oversized
                    )
                ],
            )
            with out.map_to_host() as host:
                for t in range(BLOCK):
                    assert_equal(host[t], 0)

            with assert_raises(contains="CUDA_ERROR_INVALID_VALUE"):
                ctx.enqueue_function[
                    fill_and_check_kernel[words, origin_of(out)]
                ](
                    out,
                    grid_dim=1,
                    block_dim=BLOCK,
                    shared_mem_bytes=smem_bytes,
                )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
