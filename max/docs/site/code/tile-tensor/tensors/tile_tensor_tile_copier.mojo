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
# DOC: tile-tensor/tensors.mdx

from std.sys import has_accelerator

# start-tile-copier-example
from max.gpu import (
    thread_idx,
    block_idx,
    global_idx,
    barrier,
    WARP_SIZE,
)
from max.gpu.host import DeviceContext
from max.gpu.memory import async_copy_commit_group, async_copy_wait_all
from layout import MutTileTensor, TileTensor, stack_allocation
from layout.tile_io import (
    GenericToSharedAsyncTileCopier,
    SharedToGenericTileCopier,
)
from layout.layout import row_major
from std.sys import align_of


def tile_copier_example() raises:
    comptime dtype = DType.float32
    comptime rows = 128
    comptime cols = 128
    comptime block_size = 16
    comptime num_row_blocks = rows // block_size
    comptime num_col_blocks = cols // block_size
    comptime input_layout = row_major[rows, cols]()
    comptime simd_width = 4

    def kernel(
        tensor: MutTileTensor[
            dtype, type_of(input_layout), MutUnsafeUntrackedOrigin
        ],
    ):
        comptime assert tensor.flat_rank == 2
        var global_tile = tensor.tile[block_size, block_size](
            Int(block_idx.y), Int(block_idx.x)
        )
        comptime tile_layout = row_major[block_size, block_size]()
        var shared_tile = stack_allocation[
            dtype,
            address_space=.shared,
            alignment=align_of[SIMD[dtype, simd_width]](),
        ](tile_layout)
        comptime assert shared_tile.flat_rank == 2

        comptime thread_layout = row_major[
            WARP_SIZE // simd_width, simd_width
        ]()

        GenericToSharedAsyncTileCopier[
            thread_layout, num_threads=block_size * block_size
        ]().copy(
            shared_tile.vectorize[1, simd_width](),
            global_tile.vectorize[1, simd_width](),
        )
        async_copy_commit_group()
        async_copy_wait_all()
        barrier()

        if global_idx.y < rows and global_idx.x < cols:
            shared_tile[thread_idx.y, thread_idx.x] = (
                shared_tile[thread_idx.y, thread_idx.x] + 1
            )
        barrier()

        SharedToGenericTileCopier[
            thread_layout, num_threads=block_size * block_size
        ]().copy(
            global_tile.vectorize[1, simd_width](),
            shared_tile.vectorize[1, simd_width](),
        )

    var ctx = DeviceContext()
    var host_buf = ctx.enqueue_create_host_buffer[dtype](rows * cols)
    var dev_buf = ctx.enqueue_create_buffer[dtype](rows * cols)
    for i in range(rows * cols):
        host_buf[i] = Float32(i)
    var tensor = TileTensor(dev_buf, input_layout)
    ctx.enqueue_copy(dev_buf, host_buf)
    ctx.enqueue_function[kernel](
        tensor,
        grid_dim=(num_col_blocks, num_row_blocks),
        block_dim=(block_size, block_size),
    )
    ctx.enqueue_copy(host_buf, dev_buf)
    ctx.synchronize()
    # Mojo destroys a value after its last use. Using `dev_buf` here keeps
    # it alive until the queued work no longer needs it.
    _ = dev_buf^
    for i in range(rows * cols):
        if host_buf[i] != Float32(i + 1):
            raise Error(
                String("Unexpected value ", host_buf[i], " at position ", i)
            )


# end-tile-copier-example


def main() raises:
    if has_accelerator():
        tile_copier_example()
    else:
        print("No accelerator, skipping examples that require a GPU.")
