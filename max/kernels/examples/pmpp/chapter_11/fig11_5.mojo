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
from std.memory import unsafe_stack_allocation

from std.math import abs

# ========================== CONFIGURATION ==========================
comptime SEG_SIZE = 256


# ========================== KERNEL CODE ==========================
def scan_kernel(
    input: ImmPointer[Float32, ImmUnsafeUntrackedOrigin],
    output: MutPointer[Float32, MutUnsafeUntrackedOrigin],
    N: UInt32,
):
    """Kogge-Stone scan with double-buffering using shared memory.

    Args:
        input: Input array.
        output: Output array for scan result.
        N: Number of elements.
    """
    # Allocate shared memory for two buffers
    var bufferA = unsafe_stack_allocation[
        SEG_SIZE,
        Float32,
        address_space=.shared,
    ]()
    var bufferB = unsafe_stack_allocation[
        SEG_SIZE,
        Float32,
        address_space=.shared,
    ]()

    var tx = thread_idx.x
    var idx = block_idx.x * SEG_SIZE + tx

    # Read input into first buffer
    bufferA.unsafe_offset(tx)[] = input.unsafe_offset(idx)[]

    # Ping-pong between buffers
    var in_buffer = bufferA
    var out_buffer = bufferB

    var stride = 1
    while stride < Int(N):
        barrier()
        var addend = Float32(0.0)
        if tx >= stride:
            addend = in_buffer.unsafe_offset(tx - stride)[]
        # Add it to output buffer position
        out_buffer.unsafe_offset(tx)[] = addend + in_buffer.unsafe_offset(tx)[]

        # Swap buffers
        var tmp = in_buffer
        in_buffer = out_buffer
        out_buffer = tmp
        stride *= 2

    output.unsafe_offset(idx)[] = in_buffer.unsafe_offset(tx)[]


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
    """Example usage of Kogge-Stone scan with double-buffering."""
    comptime N = SEG_SIZE
    comptime dtype = DType.float32

    # Allocate host memory
    var h_input = List(length=N, fill=Float32(1.0))
    var h_output = List(length=N, fill=Float32(0))
    var h_ref = List(length=N, fill=Float32(0))

    print(
        (
            "Launching Kogge-Stone scan with double-buffering (Fig 11.5) with 1"
            " block and"
        ),
        SEG_SIZE,
        "threads",
    )

    with DeviceContext() as ctx:
        # Device memory allocation
        var d_input = ctx.enqueue_create_buffer[dtype](N)
        var d_output = ctx.enqueue_create_buffer[dtype](N)

        # Copy data to device
        ctx.enqueue_copy(d_input, h_input)

        # Launch kernel (single block)
        ctx.enqueue_function[scan_kernel](
            d_input,
            d_output,
            UInt32(N),
            grid_dim=(1, 1, 1),
            block_dim=(SEG_SIZE, 1, 1),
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
