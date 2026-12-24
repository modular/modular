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

from max.gpu import block_idx, thread_idx, WARP_SIZE
from max.gpu.sync import barrier
from max.gpu.host import DeviceContext
from std.memory import unsafe_stack_allocation
from max.gpu.primitives.id import lane_id, warp_id
from max.gpu.primitives.warp import shuffle_up

from std.math import abs
from std.utils import StaticTuple

# ========================== CONFIGURATION ==========================
comptime BLOCK_DIM = 256
comptime COARSE_FACTOR = 4
comptime NUM_WARPS = BLOCK_DIM // WARP_SIZE


# ========================== DEVICE FUNCTIONS ==========================
def warp_scan(val: Float32) -> Float32:
    """Warp-level inclusive scan using shuffle operations.

    Args:
        val: Value from current thread.

    Returns:
        Inclusive scan result for this thread.
    """
    var result = val

    # Kogge-Stone scan within a warp
    var stride = UInt32(1)
    while stride < UInt32(WARP_SIZE):
        var left_val = shuffle_up(result, stride)
        if UInt32(lane_id()) >= stride:
            result += left_val
        stride *= 2

    return result


# ========================== KERNEL CODE ==========================
def scan_kernel(
    input: ImmPointer[Float32, ImmUnsafeUntrackedOrigin],
    output: MutPointer[Float32, MutUnsafeUntrackedOrigin],
    N: UInt32,
):
    """Scan kernel with register tiling and thread coarsening.

    Args:
        input: Input array.
        output: Output array for scan result.
        N: Number of elements.
    """
    var block_segment = block_idx.x * COARSE_FACTOR * BLOCK_DIM

    # Allocate shared memory
    var buffer_s = unsafe_stack_allocation[
        COARSE_FACTOR * BLOCK_DIM,
        Float32,
        address_space=.shared,
    ]()
    var warp_sums = unsafe_stack_allocation[
        NUM_WARPS,
        Float32,
        address_space=.shared,
    ]()
    var thread_sums = unsafe_stack_allocation[
        BLOCK_DIM,
        Float32,
        address_space=.shared,
    ]()

    # Load data to shared memory
    for c in range(COARSE_FACTOR):
        buffer_s.unsafe_offset(
            c * BLOCK_DIM + thread_idx.x
        )[] = input.unsafe_offset(
            block_segment + c * BLOCK_DIM + thread_idx.x
        )[]

    barrier()

    # Scan thread subsegment using registers
    var thread_segment = thread_idx.x * COARSE_FACTOR
    var buffer_r = StaticTuple[Float32, COARSE_FACTOR]()
    buffer_r[0] = buffer_s.unsafe_offset(thread_segment)[]

    comptime for c in range(1, COARSE_FACTOR):
        buffer_r[c] = (
            buffer_s.unsafe_offset(thread_segment + c)[] + buffer_r[c - 1]
        )

    # Block-wide scan of thread sums using warp primitives
    var thread_sum = buffer_r[COARSE_FACTOR - 1]

    # Inline block scan with the pre-allocated warp_sums
    var result = warp_scan(thread_sum)

    # Collect warp sums
    if UInt32(lane_id()) == UInt32(WARP_SIZE - 1):
        warp_sums.unsafe_offset(warp_id())[] = result

    barrier()

    # Scan warp sums (only first warp participates)
    if warp_id() == 0:
        var warp_sum = Float32(0.0)
        if thread_idx.x < NUM_WARPS:
            warp_sum = warp_sums.unsafe_offset(thread_idx.x)[]
        warp_sum = warp_scan(warp_sum)
        if thread_idx.x < NUM_WARPS:
            warp_sums.unsafe_offset(thread_idx.x)[] = warp_sum

    barrier()

    # Add previous warp's scanned sum
    if warp_id() > 0:
        result += warp_sums.unsafe_offset(warp_id() - 1)[]

    # Store thread partial sums
    thread_sums.unsafe_offset(thread_idx.x)[] = result

    barrier()

    # Add previous thread's partial sums
    var prev_partial_sum = Float32(0.0)
    if thread_idx.x > 0:
        prev_partial_sum = thread_sums.unsafe_offset(thread_idx.x - 1)[]

    comptime for c in range(COARSE_FACTOR):
        buffer_s.unsafe_offset(thread_segment + c)[] = (
            buffer_r[c] + prev_partial_sum
        )

    barrier()

    # Write output
    for c in range(COARSE_FACTOR):
        output.unsafe_offset(
            block_segment + c * BLOCK_DIM + thread_idx.x
        )[] = buffer_s.unsafe_offset(c * BLOCK_DIM + thread_idx.x)[]


# ========================== TEST CODE ==========================
def cpu_scan(
    input: ImmPointer[Float32, _],
    output: MutPointer[Float32, _],
    N: UInt32,
):
    """CPU reference scan implementation.

    Args:
        input: Input array.
        output: Output array for scan result.
        N: Number of elements.
    """
    output[] = input[]
    for i in range(1, Int(N)):
        output.unsafe_offset(i)[] = (
            output.unsafe_offset(i - 1)[] + input.unsafe_offset(i)[]
        )


def main() raises:
    """Example usage of scan kernel with register tiling."""
    comptime N = COARSE_FACTOR * BLOCK_DIM
    comptime dtype = DType.float32

    # Allocate host memory
    var h_input = List(length=N, fill=Float32(1.0))
    var h_output = List(length=N, fill=Float32(0))
    var h_ref = List(length=N, fill=Float32(0))

    print(
        "Launching scan with register tiling (Fig 11.13) with 1 block,",
        BLOCK_DIM,
        "threads, COARSE_FACTOR=",
        COARSE_FACTOR,
    )
    print("Processing", N, "elements")

    with DeviceContext() as ctx:
        # Device memory allocation
        var d_input = ctx.enqueue_create_buffer[dtype](N)
        var d_output = ctx.enqueue_create_buffer[dtype](N)

        # Copy data to device
        ctx.enqueue_copy(d_input, h_input)

        # Launch kernel (single block with register tiling)
        ctx.enqueue_function[scan_kernel](
            d_input,
            d_output,
            UInt32(N),
            grid_dim=(1, 1, 1),
            block_dim=(BLOCK_DIM, 1, 1),
        )

        # Copy result back to host
        ctx.enqueue_copy(h_output, d_output)
        ctx.synchronize()

    # Run CPU reference
    cpu_scan(h_input.unsafe_ptr(), h_ref.unsafe_ptr(), N)

    # Verify results
    var errors = 0
    for i in range(N):
        if abs(h_output[i] - h_ref[i]) > 1e-5:
            if errors < 10:
                print(
                    "Error at index",
                    i,
                    ": CPU=",
                    h_ref[i],
                    ", GPU=",
                    h_output[i],
                )
            errors += 1

    if errors == 0:
        print("SUCCESS: All values match!")
    else:
        print("FAILED: Found", errors, "errors")
