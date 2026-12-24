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

"""Figure 15.14: Matrix multiplication with double buffering (software pipelining)."""

from std.math import ceildiv
from max.gpu import block_idx, thread_idx
from max.gpu.sync import barrier
from max.gpu.host import DeviceContext
from std.itertools import product
from layout import row_major, stack_allocation
from std.testing import assert_equal

comptime bM = 64
comptime bN = 64
comptime bK = 32  # Reduced from 64 to fit double-buffered shared memory
comptime tM = 8
comptime tN = 4
comptime NUM_THREADS = 128


def mm_tiled_kernel_double_buffer(
    A: ImmPointer[Float32, ImmUnsafeUntrackedOrigin],
    B: ImmPointer[Float32, ImmUnsafeUntrackedOrigin],
    C: MutPointer[Float32, MutUnsafeUntrackedOrigin],
    M: UInt32,
    N: UInt32,
    K: UInt32,
):
    """Double-buffered tiled matrix multiplication kernel with software pipelining.

    Uses TileTensor for shared/local memory management to demonstrate idiomatic
    Mojo GPU programming while maintaining CUDA algorithm structure.

    Args:
        A: Input matrix A (M x K).
        B: Input matrix B (K x N).
        C: Output matrix C (M x N).
        M: Number of rows in A and C.
        N: Number of columns in B and C.
        K: Number of columns in A and rows in B.
    """
    comptime dtype = DType.float32

    var bx = block_idx.x
    var by = block_idx.y
    var tx = thread_idx.x

    var tiles_across_x = bN // tN
    var tile_x, tile_y = divmod(tx, tiles_across_x)

    var bRow = bx * bM
    var bCol = by * bN
    var tRow = tile_x * tM
    var tCol = tile_y * tN

    var dst_reg = stack_allocation[dtype, address_space=.local](
        row_major[tM, tN]()
    )
    _ = dst_reg.fill(0)

    var a_smem_0 = stack_allocation[dtype, address_space=.shared](
        row_major[bM, bK]()
    )
    var a_smem_1 = stack_allocation[dtype, address_space=.shared](
        row_major[bM, bK]()
    )
    var b_smem_0 = stack_allocation[dtype, address_space=.shared](
        row_major[bK, bN]()
    )
    var b_smem_1 = stack_allocation[dtype, address_space=.shared](
        row_major[bK, bN]()
    )

    var numTiles = ceildiv(Int(K), bK)
    var curr_uses_0 = True

    # Pre-fetch first iteration tiles (tile 0) - cooperative loading
    var curr_offset = 0
    var num_rows_per_tile_a = NUM_THREADS // bK
    var num_subtiles_a = bM // num_rows_per_tile_a

    for subtile in range(num_subtiles_a):
        var row, col = divmod(tx, bK)
        row += subtile * num_rows_per_tile_a
        var global_row = bRow + row
        var global_col = curr_offset + col

        if global_row < Int(M) and global_col < Int(K):
            a_smem_0[row, col] = A.unsafe_offset(
                global_row * Int(K) + global_col
            )[]
        else:
            a_smem_0[row, col] = 0.0

    var num_rows_per_tile_b = NUM_THREADS // bN
    var num_subtiles_b = bK // num_rows_per_tile_b

    for subtile in range(num_subtiles_b):
        var row, col = divmod(tx, bN)
        row += subtile * num_rows_per_tile_b
        var global_row = curr_offset + row
        var global_col = bCol + col

        if global_row < Int(K) and global_col < Int(N):
            b_smem_0[row, col] = B.unsafe_offset(
                global_row * Int(N) + global_col
            )[]
        else:
            b_smem_0[row, col] = 0.0

    barrier()

    # Software pipeline: overlap compute with memory loads
    for tile in range(numTiles - 1):
        # Pre-fetch next iteration tiles
        curr_offset = (tile + 1) * bK

        # Load next tiles into alternate buffer
        if curr_uses_0:
            # Load into buffer 1
            for subtile in range(num_subtiles_a):
                var row, col = divmod(tx, bK)
                row += subtile * num_rows_per_tile_a
                var global_row = bRow + row
                var global_col = curr_offset + col

                if global_row < Int(M) and global_col < Int(K):
                    a_smem_1[row, col] = A.unsafe_offset(
                        global_row * Int(K) + global_col
                    )[]
                else:
                    a_smem_1[row, col] = 0.0

            for subtile in range(num_subtiles_b):
                var row, col = divmod(tx, bN)
                row += subtile * num_rows_per_tile_b
                var global_row = curr_offset + row
                var global_col = bCol + col

                if global_row < Int(K) and global_col < Int(N):
                    b_smem_1[row, col] = B.unsafe_offset(
                        global_row * Int(N) + global_col
                    )[]
                else:
                    b_smem_1[row, col] = 0.0

            # Compute with buffer 0
            for row in range(tM):
                for col in range(tN):
                    for k in range(bK):
                        var a_val = a_smem_0[tRow + row, k]
                        var b_val = b_smem_0[k, tCol + col]
                        dst_reg[row, col] = dst_reg[row, col] + a_val * b_val
        else:
            # Load into buffer 0
            for subtile in range(num_subtiles_a):
                var row, col = divmod(tx, bK)
                row += subtile * num_rows_per_tile_a
                var global_row = bRow + row
                var global_col = curr_offset + col

                if global_row < Int(M) and global_col < Int(K):
                    a_smem_0[row, col] = A.unsafe_offset(
                        global_row * Int(K) + global_col
                    )[]
                else:
                    a_smem_0[row, col] = 0.0

            for subtile in range(num_subtiles_b):
                var row, col = divmod(tx, bN)
                row += subtile * num_rows_per_tile_b
                var global_row = curr_offset + row
                var global_col = bCol + col

                if global_row < Int(K) and global_col < Int(N):
                    b_smem_0[row, col] = B.unsafe_offset(
                        global_row * Int(N) + global_col
                    )[]
                else:
                    b_smem_0[row, col] = 0.0

            # Compute with buffer 1
            for row in range(tM):
                for col in range(tN):
                    for k in range(bK):
                        var a_val = a_smem_1[tRow + row, k]
                        var b_val = b_smem_1[k, tCol + col]
                        dst_reg[row, col] = dst_reg[row, col] + a_val * b_val

        barrier()
        curr_uses_0 = not curr_uses_0

    # Compute with last iteration tiles
    if curr_uses_0:
        for row in range(tM):
            for col in range(tN):
                for k in range(bK):
                    var a_val = a_smem_0[tRow + row, k]
                    var b_val = b_smem_0[k, tCol + col]
                    dst_reg[row, col] = dst_reg[row, col] + a_val * b_val
    else:
        for row in range(tM):
            for col in range(tN):
                for k in range(bK):
                    var a_val = a_smem_1[tRow + row, k]
                    var b_val = b_smem_1[k, tCol + col]
                    dst_reg[row, col] = dst_reg[row, col] + a_val * b_val

    # Write results to global memory
    for row in range(tM):
        for col in range(tN):
            var out_row = bRow + tRow + row
            var out_col = bCol + tCol + col

            if out_row < Int(M) and out_col < Int(N):
                var val = dst_reg[row, col]
                C.unsafe_offset(out_row * Int(N) + out_col)[] = val[0]


def cpu_mm(
    A: Pointer[Float32, _],
    B: Pointer[Float32, _],
    C: MutPointer[Float32, _],
    M: Int,
    N: Int,
    K: Int,
):
    """CPU matrix multiplication for verification.

    Args:
        A: Input matrix A (M x K).
        B: Input matrix B (K x N).
        C: Output matrix C (M x N).
        M: Number of rows in A and C.
        N: Number of columns in B and C.
        K: Number of columns in A and rows in B.
    """
    for i, j in product(range(M), range(N)):
        var sum = Float32(0.0)
        for k in range(K):
            sum += A.unsafe_offset(i * K + k)[] * B.unsafe_offset(k * N + j)[]
        C.unsafe_offset(i * N + j)[] = sum


def main() raises:
    comptime M = 1024
    comptime N = 1024
    comptime K = 1024
    comptime dtype = DType.float32

    print(
        "Testing double-buffered matrix multiplication:",
        M,
        "x",
        K,
        "*",
        K,
        "x",
        N,
        "=",
        M,
        "x",
        N,
    )
    print("Using TileTensor for shared/local memory management")

    # Allocate host memory
    var h_C_gpu = List(length=M * N, fill=Float32(0))
    var h_C_cpu = List(length=M * N, fill=Float32(0))

    # Initialize matrices
    print("Initializing matrices...")
    var h_A = List[Float32](length=M * K, fill_with=lambda i: Float32(i + 1))
    var h_B = List[Float32](length=K * N, fill_with=lambda i: Float32(i + 1))

    # GPU computation
    with DeviceContext() as ctx:
        # Allocate device memory
        var d_A = ctx.enqueue_create_buffer[dtype](M * K)
        var d_B = ctx.enqueue_create_buffer[dtype](K * N)
        var d_C = ctx.enqueue_create_buffer[dtype](M * N)

        # Copy data to device
        print("Copying data to GPU...")
        ctx.enqueue_copy(d_A, h_A)
        ctx.enqueue_copy(d_B, h_B)
        ctx.enqueue_copy(d_C, h_C_gpu)

        # Launch kernel
        var grid_x = ceildiv(M, bM)
        var grid_y = ceildiv(N, bN)

        print(
            "Launching GPU kernel with grid(",
            grid_x,
            ",",
            grid_y,
            ") and block(",
            NUM_THREADS,
            ")...",
        )
        print("Using TileTensor-based double buffering")

        ctx.enqueue_function[mm_tiled_kernel_double_buffer](
            d_A,
            d_B,
            d_C,
            UInt32(M),
            UInt32(N),
            UInt32(K),
            grid_dim=(grid_x, grid_y, 1),
            block_dim=(NUM_THREADS, 1, 1),
        )

        # Copy result back
        ctx.enqueue_copy(h_C_gpu, d_C)
        ctx.synchronize()

    # CPU verification
    print("Running CPU verification...")
    cpu_mm(h_A.unsafe_ptr(), h_B.unsafe_ptr(), h_C_cpu.unsafe_ptr(), M, N, K)
    print("CPU computation complete")

    # Verify results
    print("Verifying results...")
    var max_error = Float32(0.0)
    var avg_error = Float32(0.0)
    var num_errors = 0
    comptime tolerance = 1e-2

    for i in range(M * N):
        var error = abs(h_C_gpu[i] - h_C_cpu[i])
        var relative_error = error / (abs(h_C_cpu[i]) + 1e-7)

        if relative_error > tolerance:
            num_errors += 1
            if num_errors <= 10:
                print(
                    "Mismatch at index",
                    i,
                    ": GPU=",
                    h_C_gpu[i],
                    "CPU=",
                    h_C_cpu[i],
                    "error=",
                    error,
                )

        if error > max_error:
            max_error = error
        avg_error += error

    avg_error /= Float32(M * N)

    print("\n=== Results ===")
    print("Maximum error:", max_error)
    print("Average error:", avg_error)
    print(
        "Number of mismatches (tolerance",
        tolerance,
        "):",
        num_errors,
        "out of",
        M * N,
    )

    if num_errors == 0:
        print("✓ SUCCESS: All results match within tolerance!")
    else:
        print("✗ FAILED: Results do not match!")

    assert_equal(num_errors, 0, "Double-buffered matmul disagrees with CPU")
