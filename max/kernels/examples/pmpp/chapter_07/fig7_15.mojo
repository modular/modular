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

# Figure 7.15: Cached Tiled 2D Convolution with Constant Memory (from PMPP Chapter 7)
# Demonstrates cached tiled 2D convolution where shared memory acts as a cache
# Uses hybrid memory access: shared memory for interior, global memory for halo

from std.random import random_float64
from std.math import ceildiv
from max.gpu import block_idx, thread_idx
from max.gpu.sync import barrier
from max.gpu.host import DeviceContext
from std.itertools import product
from std.memory import unsafe_stack_allocation

# ========================== KERNEL CODE ==========================


def convolution_cached_tiled_2D_const_mem_kernel(
    N: ImmPointer[Float32, ImmUnsafeUntrackedOrigin],
    F: ImmPointer[Float32, ImmUnsafeUntrackedOrigin],
    P: MutPointer[Float32, MutUnsafeUntrackedOrigin],
    width_dev: Int32,
    height_dev: Int32,
):
    """Cached tiled 2D convolution kernel using shared memory as a cache.

    Args:
        N: Input array (device).
        F: Filter array in constant/global memory (device).
        P: Output array (device).
        width_dev: Input width.
        height_dev: Input height.
    """
    # `Int` is not device-passable; widen the fixed-width args.
    var width = Int(width_dev)
    var height = Int(height_dev)
    comptime TILE_DIM = 32
    comptime FILTER_RADIUS = 2
    comptime FILTER_WIDTH = 2 * FILTER_RADIUS + 1

    var col = block_idx.x * TILE_DIM + thread_idx.x
    var row = block_idx.y * TILE_DIM + thread_idx.y

    # Allocate shared memory for input tile (core only, no halo)
    var N_s = unsafe_stack_allocation[
        TILE_DIM * TILE_DIM,
        Float32,
        address_space=.shared,
    ]()

    # Load input tile into shared memory
    var tx = thread_idx.x
    var ty = thread_idx.y

    if row < height and col < width:
        N_s.unsafe_offset(ty * TILE_DIM + tx)[] = N.unsafe_offset(
            row * width + col
        )[]
    else:
        N_s.unsafe_offset(ty * TILE_DIM + tx)[] = Float32(0.0)

    barrier()

    # Calculating output elements
    # turning off the threads at the edges of the block
    if col < width and row < height:
        var Pvalue = Float32(0.0)
        for fRow in range(FILTER_WIDTH):
            for fCol in range(FILTER_WIDTH):
                var sRow = ty - FILTER_RADIUS + fRow
                var sCol = tx - FILTER_RADIUS + fCol

                # Check if the needed element is in shared memory
                if (
                    sRow >= 0
                    and sRow < TILE_DIM
                    and sCol >= 0
                    and sCol < TILE_DIM
                ):
                    # Data is in shared memory - use it (fast!)
                    Pvalue += (
                        F.unsafe_offset(fRow * FILTER_WIDTH + fCol)[]
                        * N_s.unsafe_offset(sRow * TILE_DIM + sCol)[]
                    )
                else:
                    # Data is NOT in shared memory - fetch from global memory
                    var gRow = row - FILTER_RADIUS + fRow
                    var gCol = col - FILTER_RADIUS + fCol
                    if (
                        gRow >= 0
                        and gRow < height
                        and gCol >= 0
                        and gCol < width
                    ):
                        Pvalue += F.unsafe_offset(
                            fRow * FILTER_WIDTH + fCol
                        )[] * Float32(N.unsafe_offset(gRow * width + gCol)[])

        P.unsafe_offset(row * width + col)[] = Pvalue


def convolution_cached_tiled_2d_const_mem(
    h_in: ImmPointer[Float32, _],
    h_filter: ImmPointer[Float32, _],
    h_out: MutPointer[Float32, _],
    width: Int,
    height: Int,
    ctx: DeviceContext,
) raises:
    """Host function for cached tiled 2D convolution with shared memory.

    Args:
        h_in: Input array (host).
        h_filter: Filter array (host).
        h_out: Output array (host).
        width: Input width.
        height: Input height.
        ctx: Device context for GPU operations.
    """
    comptime dtype = DType.float32
    comptime TILE_DIM = 32
    comptime FILTER_RADIUS = 2
    comptime FILTER_WIDTH = 2 * FILTER_RADIUS + 1

    var in_size = width * height
    var filter_size = FILTER_WIDTH * FILTER_WIDTH

    # Allocate device memory
    var d_in = ctx.enqueue_create_buffer[dtype](in_size)
    var d_filter = ctx.enqueue_create_buffer[dtype](filter_size)
    var d_out = ctx.enqueue_create_buffer[dtype](in_size)

    # Copy data to device
    ctx.enqueue_copy(d_in, h_in)
    ctx.enqueue_copy(d_filter, h_filter)

    # Configure kernel launch with cached tiling configuration
    var grid_dim_x = ceildiv(width, TILE_DIM)
    var grid_dim_y = ceildiv(height, TILE_DIM)

    # Launch kernel
    ctx.enqueue_function[convolution_cached_tiled_2D_const_mem_kernel](
        d_in,
        d_filter,
        d_out,
        Int32(width),
        Int32(height),
        grid_dim=(grid_dim_x, grid_dim_y, 1),
        block_dim=(TILE_DIM, TILE_DIM, 1),
    )

    # Copy result back to host
    ctx.enqueue_copy(h_out, d_out)
    ctx.synchronize()


# ========================== TEST CODE ==========================


def cpu_2d_conv(
    inarr: ImmPointer[Float32, _],
    outarr: MutPointer[Float32, _],
    width: Int,
    height: Int,
    h_filter: ImmPointer[Float32, _],
    filter_width: Int,
    r: Int,
):
    """CPU reference implementation for 2D convolution.

    Args:
        inarr: Input array.
        outarr: Output array.
        width: Input width.
        height: Input height.
        h_filter: Filter array.
        filter_width: Filter width.
        r: Filter radius.
    """
    for row, col in product(range(height), range(width)):
        var out = row * width + col
        outarr.unsafe_offset(out)[] = 0.0
        for dr, dc in product(range(-r, r + 1), range(-r, r + 1)):
            var nr = row + dr
            var fr = dr + r
            var nc = col + dc
            var fc = dc + r
            if 0 <= nr and nr < height and 0 <= nc and nc < width:
                outarr.unsafe_offset(out)[] += (
                    h_filter.unsafe_offset(fr * filter_width + fc)[]
                    * inarr.unsafe_offset(nr * width + nc)[]
                )


def main() raises:
    comptime FILTER_RADIUS = 2
    var w = 128
    var h = 256
    var in_elements = h * w
    var filter_width = 2 * FILTER_RADIUS + 1
    var filter_elements = filter_width * filter_width

    # Allocate host memory
    var h_in = List(length=in_elements, fill=Float32(0))
    var h_filter = List(length=filter_elements, fill=Float32(0))
    var h_out = List(length=in_elements, fill=Float32(0))
    var h_ref = List(length=in_elements, fill=Float32(0))

    # Initialize input and filter with random values
    for i in range(in_elements):
        h_in[i] = random_float64().cast[.float32]()
    for i in range(filter_elements):
        h_filter[i] = random_float64().cast[.float32]()

    # Run GPU convolution
    with DeviceContext() as ctx:
        convolution_cached_tiled_2d_const_mem(
            h_in.unsafe_ptr(),
            h_filter.unsafe_ptr(),
            h_out.unsafe_ptr(),
            w,
            h,
            ctx,
        )

    # Run CPU reference
    cpu_2d_conv(
        h_in.unsafe_ptr(),
        h_ref.unsafe_ptr(),
        w,
        h,
        h_filter.unsafe_ptr(),
        filter_width,
        FILTER_RADIUS,
    )

    # Verify results
    var errors = 0
    for i, j in product(range(h), range(w)):
        var idx = i * w + j
        var diff = abs(h_ref[idx] - h_out[idx])
        var rel = diff / (abs(h_ref[idx]) + 1e-7)
        if rel > 1e-3:
            if errors < 10:
                print(
                    "Error at (",
                    i,
                    ",",
                    j,
                    "): CPU=",
                    h_ref[idx],
                    ", GPU=",
                    h_out[idx],
                    ", diff=",
                    diff,
                )
            errors += 1

    if errors > 0:
        print("FAILED: Total errors:", errors)
    else:
        print("SUCCESS: All values match!")
