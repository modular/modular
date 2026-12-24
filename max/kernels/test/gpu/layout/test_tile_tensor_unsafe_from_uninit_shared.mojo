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
"""Tests a `TileTensor` over `Array.uninitialized()` storage in shared memory.
"""

from layout import TileTensor, row_major
from max.gpu import barrier, thread_idx
from max.gpu.host import DeviceContext
from std.testing import assert_equal

comptime ROWS = 4
comptime COLS = 8
comptime THREADS = ROWS * COLS


def unsafe_from_uninit_kernel(
    output: MutPointer[UInt32, MutUnsafeUntrackedOrigin]
):
    @__address_space(.shared)
    var storage = Array[UInt32, THREADS].uninitialized()
    var tensor = TileTensor(
        unsafe_from_uninit=storage, layout=row_major[ROWS, COLS]()
    )
    comptime assert type_of(tensor).address_space == .shared

    # Each thread reads back the element that another thread wrote, so the
    # result depends on the threads sharing the storage.
    var t = Int(thread_idx.x)
    tensor[t // COLS, t % COLS] = UInt32(t * 2)
    barrier()
    var other = THREADS - 1 - t
    output.unsafe_offset(t).unsafe_store(tensor[other // COLS, other % COLS])


def test_unsafe_from_uninit_in_shared_memory() raises:
    with DeviceContext() as ctx:
        var out_device = ctx.enqueue_create_buffer[.uint32](THREADS)
        ctx.enqueue_function[unsafe_from_uninit_kernel](
            out_device, grid_dim=1, block_dim=THREADS
        )
        ctx.synchronize()
        with out_device.map_to_host() as out_host:
            for t in range(THREADS):
                assert_equal(
                    out_host[t],
                    UInt32((THREADS - 1 - t) * 2),
                    msg=String("thread ", t),
                )


# The kernel only builds for a GPU, so the test is called here rather than
# discovered from every function in the module.
def main() raises:
    test_unsafe_from_uninit_in_shared_memory()
