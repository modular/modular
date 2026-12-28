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

from max.gpu import block_idx, thread_idx
from max.gpu.sync import barrier
from max.gpu.host import DeviceContext
from std.math import ceildiv
from std.atomic import Atomic
from std.random import random_ui64

# ========================== CONFIGURATION ==========================
comptime NUM_BINS = 256


# ========================== KERNEL CODE ==========================
def histogram_kernel(
    image: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
    bins: MutPointer[UInt32, MutUnsafeUntrackedOrigin],
    bins_pool: MutPointer[UInt32, MutUnsafeUntrackedOrigin],
    width: UInt32,
    height: UInt32,
):
    """GPU histogram kernel using block-level privatization with global memory.

    Args:
        image: Input image data.
        bins: Output histogram bins (global).
        bins_pool: Private bins per block in global memory.
        width: Image width.
        height: Image height.
    """
    # Each block gets its own private copy of bins in global memory
    var bins_priv = bins_pool.unsafe_offset(block_idx.x * NUM_BINS)

    var i = UInt32(block_idx.x) * UInt32(256) + UInt32(thread_idx.x)
    if i < width * height:
        var b = image.unsafe_offset(Int(i))[]
        _ = Atomic.fetch_add(bins_priv.unsafe_offset(Int(b)), UInt32(1))

    barrier()

    # Aggregate private bins to global bins
    var b = UInt32(thread_idx.x)
    while b < NUM_BINS:
        if bins_priv.unsafe_offset(Int(b))[] > 0:
            _ = Atomic.fetch_add(
                bins.unsafe_offset(Int(b)), bins_priv.unsafe_offset(Int(b))[]
            )
        b += UInt32(256)


# ========================== TEST CODE ==========================
def cpu_histogram(
    image: ImmPointer[UInt8, _],
    bins: MutPointer[UInt32, _],
    width: UInt32,
    height: UInt32,
):
    """CPU reference histogram implementation.

    Args:
        image: Input image data.
        bins: Output histogram bins.
        width: Image width.
        height: Image height.
    """
    for i in range(Int(width * height)):
        bins.unsafe_offset(Int(image.unsafe_offset(i)[]))[] += 1


def main() raises:
    """Example usage of GPU histogram with block-level privatization."""
    var width = UInt32(1024)
    var height = UInt32(1024)
    var total_pixels = Int(width * height)

    # Host memory allocation
    var h_image = List(length=total_pixels, fill=UInt8(0))
    var h_bins = List(length=NUM_BINS, fill=UInt32(0))
    var h_ref = List(length=NUM_BINS, fill=UInt32(0))

    # Calculate number of blocks
    var threads_per_block = 256
    var blocks = ceildiv(total_pixels, threads_per_block)

    # Initialize image with random values
    for i in range(total_pixels):
        h_image[i] = UInt8(random_ui64(0, NUM_BINS - 1))

    print(
        "Launching histogram kernel (Fig 9.9) with",
        blocks,
        "blocks and",
        threads_per_block,
        "threads",
    )
    print("Private bins per block in global memory")

    with DeviceContext() as ctx:
        # Device memory allocation
        var d_image = ctx.enqueue_create_buffer[.uint8](total_pixels)
        var d_bins = ctx.enqueue_create_buffer[.uint32](NUM_BINS)
        var d_bins_pool = ctx.enqueue_create_buffer[.uint32](blocks * NUM_BINS)

        # Copy data to device
        ctx.enqueue_copy(d_image, h_image)
        ctx.enqueue_copy(d_bins, h_bins)

        # Zero out bins_pool
        var zeros = List(length=blocks * NUM_BINS, fill=UInt32(0))
        ctx.enqueue_copy(d_bins_pool, zeros)

        # Launch kernel
        ctx.enqueue_function[histogram_kernel](
            d_image,
            d_bins,
            d_bins_pool,
            width,
            height,
            grid_dim=(blocks, 1, 1),
            block_dim=(threads_per_block, 1, 1),
        )

        # Copy result back to host
        ctx.enqueue_copy(h_bins, d_bins)
        ctx.synchronize()
        # Keep `zeros` alive until its async copy completes.
        _ = zeros^

    # Run CPU reference
    cpu_histogram(h_image.unsafe_ptr(), h_ref.unsafe_ptr(), width, height)

    # Verify results
    var errors = 0
    for i in range(NUM_BINS):
        if h_ref[i] != h_bins[i]:
            if errors < 10:
                print(
                    "Error at bin", i, ": CPU=", h_ref[i], ", GPU=", h_bins[i]
                )
            errors += 1

    if errors == 0:
        print("SUCCESS: All values match!")
    else:
        print("FAILED: Found", errors, "errors")
