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
"""Tests the 15-bit tcgen05 smem descriptor address field on Rubin (SM107).

Rubin has 327 KiB of shared memory. A 14-bit start-address field of 16-byte
units only reaches 256 KiB, so an operand placed above 256 KiB needs bit 14.
The launch uses the oversized shared memory mode, which Rubin needs for more
than the default 228 KiB per block.
"""

from max.gpu.compute.arch.mma_nvidia_sm100 import (
    MMASmemDescriptor,
    MMASmemDescriptorPair,
)
from max.gpu.host import DeviceContext, LaunchAttribute, SharedMemoryMode
from max.gpu.host.nvidia.tma import TensorMapSwizzle
from max.gpu.memory import external_memory
from std.testing import TestSuite, assert_equal, assert_true

comptime SMEM_BYTES = 320 * 1024
# Above the 256 KiB a 14-bit address field can reach.
comptime HIGH_OFFSET = 288 * 1024
# Below 256 KiB; the add test steps from here across the 256 KiB boundary.
comptime LOW_OFFSET = 192 * 1024
comptime LBO = 16
comptime SBO = 1024
comptime ADDR_MASK_15 = UInt32((1 << 15) - 1)


def _smem_desc_probe(out_buf: Pointer[UInt32, MutAnyOrigin]):
    var smem = external_memory[UInt8, address_space=.shared, alignment=1024]()
    var high = smem.unsafe_offset(HIGH_OFFSET)
    var low = smem.unsafe_offset(LOW_OFFSET)

    var desc = MMASmemDescriptor.create[
        SBO, LBO, TensorMapSwizzle.SWIZZLE_128B
    ](high)
    var pair = MMASmemDescriptorPair.create[
        SBO, LBO, TensorMapSwizzle.SWIZZLE_128B
    ](high).descriptor()
    var added = MMASmemDescriptor.create[
        SBO, LBO, TensorMapSwizzle.SWIZZLE_128B
    ](low) + (HIGH_OFFSET - LOW_OFFSET)
    var pair_added = (
        MMASmemDescriptorPair.create[SBO, LBO, TensorMapSwizzle.SWIZZLE_128B](
            low
        )
        + UInt32(HIGH_OFFSET - LOW_OFFSET)
    ).descriptor()

    out_buf.unsafe_offset(0)[] = UInt32(Int(high))
    out_buf.unsafe_offset(1)[] = UInt32(desc.desc & 0xFFFFFFFF)
    out_buf.unsafe_offset(2)[] = UInt32(pair.desc & 0xFFFFFFFF)
    out_buf.unsafe_offset(3)[] = UInt32(added.desc & 0xFFFFFFFF)
    out_buf.unsafe_offset(4)[] = UInt32(pair_added.desc & 0xFFFFFFFF)


def _check_low_word(name: String, low_word: UInt32, addr: UInt32) raises:
    assert_equal(
        low_word & ADDR_MASK_15,
        (addr >> 4) & ADDR_MASK_15,
        String(name, ": start address bits 0-14"),
    )
    assert_equal((low_word >> 15) & 1, UInt32(0), String(name, ": bit 15"))
    assert_equal(
        (low_word >> 16) & ADDR_MASK_15,
        UInt32(LBO >> 4),
        String(name, ": LBO bits 16-30"),
    )


def test_rubin_smem_desc_above_256k() raises:
    with DeviceContext() as ctx:
        var out_buf = ctx.enqueue_create_buffer[DType.uint32](5)
        ctx.enqueue_function[_smem_desc_probe](
            out_buf,
            grid_dim=1,
            block_dim=1,
            shared_mem_bytes=SMEM_BYTES,
            attributes=[
                LaunchAttribute.from_shared_memory_mode(
                    SharedMemoryMode.allow_oversized
                )
            ],
        )
        with out_buf.map_to_host() as h:
            var addr = h[0]
            # The probe is only meaningful if the operand needs bit 14.
            assert_true(
                (addr >> 4) >= UInt32(1 << 14),
                String("probe address ", addr, " is not above 256 KiB"),
            )
            _check_low_word("MMASmemDescriptor.create", h[1], addr)
            _check_low_word("MMASmemDescriptorPair.create", h[2], addr)
            _check_low_word("MMASmemDescriptor.__add__", h[3], addr)
            _check_low_word("MMASmemDescriptorPair.__add__", h[4], addr)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
