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

from max.gpu import thread_idx, warp_id, WARP_SIZE
from max.gpu.sync import barrier
from max.gpu.host import DeviceContext
from std.memory import unsafe_stack_allocation
from max.gpu.primitives.warp import shuffle_down
from std.random import random_float64
from std.math import abs
from std.bit import log2_floor

# ========================== CONFIGURATION ==========================
comptime BLOCK_DIM = 256


# ========================== KERNEL CODE ==========================
def warp_reduce(val: Float32) -> Float32:
    """Warp-level reduction using shuffle operations (loop unrolled).

    Args:
        val: Value from current thread.

    Returns:
        Sum of values across the warp (only valid in lane 0).
    """
    var partial_sum = val

    # Unrolled warp reduction
    comptime LOG2_WARP_SIZE = log2_floor(WARP_SIZE)

    comptime for i in range(LOG2_WARP_SIZE):
        comptime offset = 1 << (LOG2_WARP_SIZE - 1 - i)
        partial_sum += shuffle_down(partial_sum, UInt32(offset))

    return partial_sum


def warp_level_sum_reduction_kernel(
    input: ImmPointer[Float32, ImmUnsafeUntrackedOrigin],
    output: MutPointer[Float32, MutUnsafeUntrackedOrigin],
):
    """Warp-level sum reduction kernel.

    Args:
        input: Input array (in global memory).
        output: Output scalar for the sum result.
    """
    # Allocate shared memory
    var input_s = unsafe_stack_allocation[
        BLOCK_DIM,
        Float32,
        address_space=.shared,
    ]()

    var t = thread_idx.x
    # Load data into shared memory with initial reduction
    input_s.unsafe_offset(t)[] = (
        input.unsafe_offset(t)[] + input.unsafe_offset(t + BLOCK_DIM)[]
    )

    # Unrolled reduction in shared memory until we reach warp level
    comptime LOG2_BLOCK_DIM = log2_floor(BLOCK_DIM)
    comptime LOG2_WARP_SIZE = log2_floor(WARP_SIZE)
    comptime NUM_SHARED_ITERATIONS = LOG2_BLOCK_DIM - LOG2_WARP_SIZE

    comptime for s in range(NUM_SHARED_ITERATIONS):
        comptime stride = BLOCK_DIM >> (s + 1)
        barrier()
        if thread_idx.x < stride:
            input_s.unsafe_offset(t)[] += input_s.unsafe_offset(t + stride)[]

    barrier()

    # Warp 0 does the final reduction using shuffle
    var warp_idx = warp_id()
    if warp_idx == 0:
        var partial_sum = input_s.unsafe_offset(t)[]
        partial_sum = warp_reduce(partial_sum)
        if thread_idx.x == 0:
            output[] = partial_sum


# ========================== TEST CODE ==========================
def cpu_sum(
    input: ImmPointer[Float32, _],
    output: MutPointer[Float32, _],
    N: Int,
):
    """CPU reference sum implementation.

    Args:
        input: Input array.
        output: Output scalar for the sum result.
        N: Number of elements.
    """
    var sum = Float32(0.0)
    for i in range(N):
        sum += input.unsafe_offset(i)[]
    output[] = sum


def main() raises:
    """Example usage of warp-level sum reduction kernel."""
    comptime N = BLOCK_DIM * 2

    # Host memory allocation
    var h_input = List(length=N, fill=Float32(0))
    var h_output = List(length=1, fill=Float32(0))
    var h_ref = List(length=1, fill=Float32(0))

    # Initialize input with random values
    for i in range(N):
        h_input[i] = random_float64().cast[.float32]()

    print(
        (
            "Launching warp-level sum reduction kernel (Fig 10.14) with 1"
            " block and"
        ),
        BLOCK_DIM,
        "threads",
    )
    print("Uses warp-wide reduction to reduce synchronization overhead")

    with DeviceContext() as ctx:
        # Device memory allocation
        var d_input = ctx.enqueue_create_buffer[.float32](N)
        var d_output = ctx.enqueue_create_buffer[.float32](1)

        # Copy data to device
        ctx.enqueue_copy(d_input, h_input)

        # Launch kernel (single block)
        ctx.enqueue_function[warp_level_sum_reduction_kernel](
            d_input,
            d_output,
            grid_dim=(1, 1, 1),
            block_dim=(BLOCK_DIM, 1, 1),
        )

        # Copy result back to host
        ctx.enqueue_copy(h_output, d_output)
        ctx.synchronize()

    # Run CPU reference
    cpu_sum(h_input.unsafe_ptr(), h_ref.unsafe_ptr(), N)

    # Verify results
    var diff = abs(h_ref[0] - h_output[0])
    var rel = diff / (abs(h_ref[0]) + 1e-7)

    if rel > 1e-4:
        print(
            "FAILED: CPU=",
            h_ref[0],
            ", GPU=",
            h_output[0],
            ", diff=",
            diff,
            ", rel=",
            rel,
        )
    else:
        print("SUCCESS: CPU=", h_ref[0], ", GPU=", h_output[0], "match!")
